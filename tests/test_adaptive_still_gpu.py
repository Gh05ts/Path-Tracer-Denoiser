"""Opt-in real renderer/sampler/denoiser tests, including seeded refinement.

Set PATHTRACER_EXECUTABLE, PATHTRACER_ADAPTIVE_ENGINE, and
PATHTRACER_TEST_SAMPLER_ENGINE to verified production artifacts.
"""

import json
import os
from pathlib import Path
import struct
import subprocess

import numpy as np
import pytest

from wavefront_denoiser.adaptive_still import run_phase, write_json
from wavefront_denoiser.onnx_export import sha256
from wavefront_denoiser.sampling_plan import SamplingPlan, read_count_map


def checkpoint_pixels(path):
    data=path.read_bytes()
    header=struct.unpack_from("<8sIIQ6I5Q",data)
    assert header[:3] == (b"PTDIST1\0",1,88)
    width,height=header[4:6]
    pixels=width*height
    rgb=np.frombuffer(data,dtype="<f4",count=pixels*3,offset=88).reshape(height,width,3).copy()
    counts=np.frombuffer(data,dtype="<u4",count=pixels,offset=88+pixels*12).reshape(height,width).copy()
    return rgb,counts


@pytest.mark.parametrize("persistent",[False,True])
@pytest.mark.parametrize("mode",["tile","pixel"])
def test_two_networks_fresh_sample_ranges_and_resume(tmp_path,persistent,mode):
    values=[os.environ.get(name) for name in ("PATHTRACER_EXECUTABLE","PATHTRACER_ADAPTIVE_ENGINE","PATHTRACER_TEST_SAMPLER_ENGINE")]
    if not all(values): pytest.skip("Set renderer/adaptive spatial/sampler engine paths")
    renderer,spatial,sampler=[Path(value).resolve() for value in values]
    cwd=Path(__file__).resolve().parents[2]/"Wavefront-Path-Tracer"
    root=tmp_path/"run"
    command=[str(Path(os.sys.executable)),"-m","wavefront_denoiser.adaptive_still",
        "--renderer",str(renderer),"--renderer-cwd",str(cwd),"--denoiser-engine",str(spatial),
        "--sampler-engine",str(sampler),"--scene","prism","--tile-size","64","--workers","2",
        "--sampling-mode",mode,"--uniform-comparison","--output",str(root)]
    if persistent: command.append("--persistent-wavefront")
    result=subprocess.run(command,capture_output=True,text=True,timeout=180)
    assert result.returncode == 0,result.stdout+result.stderr
    plan=json.loads((root/"allocation.json").read_text())
    rgb,counts=checkpoint_pixels(root/"adaptive/render.checkpoint")
    np.testing.assert_array_equal(counts,read_count_map(plan,root/"allocation.json"))
    assert int(counts.sum()) == plan["actual_paths"] <= plan["requested_paths"]
    if mode == "pixel": assert plan["actual_paths"] == plan["requested_paths"]
    assert counts.min() >= plan["pilot_spp"] and counts.max() <= plan["max_spp"]
    configuration=json.loads((root/"run.json").read_text())
    # Force the real coordinator completed-checkpoint path (not the runner's
    # completed-phase shortcut), then verify reproduced output and raw payload.
    before=(root/"adaptive/denoised.ppm").read_bytes()
    (root/"adaptive/complete.json").unlink()
    run_phase(renderer,configuration["common_arguments"],root,"adaptive",63,spatial,2,
              plan=root/"allocation.json",cwd=cwd)
    assert (root/"adaptive/denoised.ppm").read_bytes() == before
    resumed_rgb,resumed_counts=checkpoint_pixels(root/"adaptive/render.checkpoint")
    np.testing.assert_array_equal(resumed_rgb,rgb)
    np.testing.assert_array_equal(resumed_counts,counts)
    # Uniform-priority control: pilot sample 0 plus samples 1..3 must agree
    # with a straight 0..3 render. Repeating the pilot range cannot pass this.
    shape=(plan["height"],plan["width"])
    flat=dict(plan,**SamplingPlan(mode,np.full(shape,4),plan["requested_paths"]).write_counts(root/"flat.counts.bin"))
    flat_path=root/"flat-allocation.json"
    write_json(flat_path,flat)
    run_phase(renderer,configuration["common_arguments"],root,"flat",63,spatial,2,plan=flat_path,cwd=cwd)
    actual,flat_counts=checkpoint_pixels(root/"flat/render.checkpoint")
    expected,uniform_counts=checkpoint_pixels(root/"uniform/render.checkpoint")
    np.testing.assert_array_equal(flat_counts,uniform_counts)
    np.testing.assert_allclose(actual,expected,rtol=2e-6,atol=2e-6)
    if mode == "pixel":
        # Interleave counts within warps and edge tiles; target=1 pixels have
        # no refinement paths. Compare every pixel against independent renders
        # of its full prefix, through the final absolute sample index 62.
        targets=np.array([1,2,4,63],dtype=np.uint32)[np.indices(shape).sum(axis=0)%4]
        targets[:64,:64]=1  # A whole work tile needs no refinement task.
        mixed=dict(plan,**SamplingPlan("pixel",targets,int(targets.sum())).write_counts(root/"mixed.counts.bin"))
        mixed["average_spp"]=float(targets.mean())
        mixed_path=root/"mixed.json";write_json(mixed_path,mixed)
        run_phase(renderer,configuration["common_arguments"],root,"mixed",63,spatial,2,plan=mixed_path,cwd=cwd)
        actual,mixed_counts=checkpoint_pixels(root/"mixed/render.checkpoint")
        np.testing.assert_array_equal(mixed_counts,targets)
        for spp,name in [(1,"pilot"),(2,"prefix2"),(4,"uniform"),(63,"prefix63")]:
            if spp in (2,63):
                run_phase(renderer,configuration["common_arguments"],root,name,spp,spatial,2,cwd=cwd)
            reference,_=checkpoint_pixels(root/name/"render.checkpoint")
            np.testing.assert_allclose(actual[targets==spp],reference[targets==spp],rtol=3e-6,atol=3e-6)
    # Full runner resume verifies immutable artifact/model/plan hashes too.
    result=subprocess.run(command+["--resume"],capture_output=True,text=True,timeout=30)
    assert result.returncode == 0,result.stdout+result.stderr
    assert sha256(root/"allocation.json") == (root/"allocation.sha256").read_text().strip()
