"""Still-mode export parity, area-weighted budgets, and pilot accounting."""

import json
import struct

import numpy as np
import pytest
import torch

from wavefront_denoiser.tile_allocation import allocate_tiles, count_image
from wavefront_denoiser.adaptive_still import read_sampler_frame
from wavefront_denoiser.sampling_plan import allocate_sampling_plan, read_count_map


@pytest.mark.parametrize("mode",["tile","pixel"])
@pytest.mark.parametrize("extreme",[False,True])
def test_shared_plan_roundtrip_budget_and_corruption(tmp_path,mode,extreme):
    logits=np.random.default_rng(17).normal(size=(35,51))*(1000 if extreme else 1)
    plan=allocate_sampling_plan(logits,mode=mode,tile_width=16,tile_height=16)
    assert plan.counts.min() >= 1 and plan.counts.max() <= 63
    assert plan.actual_paths <= 35*51*4
    if mode == "pixel": assert plan.actual_paths == 35*51*4
    assert not plan.counts.flags.writeable
    metadata=dict(version=2,width=51,height=35,pilot_spp=1,max_spp=63,
                  **plan.write_counts(tmp_path/"counts.bin"))
    np.testing.assert_array_equal(read_count_map(metadata,tmp_path/"allocation.json"),plan.counts)
    (tmp_path/"counts.bin").write_bytes(b"changed")
    with pytest.raises(ValueError,match="changed"): read_count_map(metadata,tmp_path/"allocation.json")


def test_pixel_allocation_independent_of_work_tiles_and_matches_ml():
    from wavefront_denoiser.allocation import allocate_samples
    logits=np.random.default_rng(25).normal(size=(37,53))*2
    pixel=allocate_sampling_plan(logits,mode="pixel",tile_width=128,tile_height=128)
    other=allocate_sampling_plan(logits,mode="pixel",tile_width=7,tile_height=9)
    np.testing.assert_array_equal(pixel.counts,other.counts)
    expected=allocate_samples(torch.from_numpy(logits)[None,None],4,
                              policy="minimum_one_exact_v1").counts[0,0].numpy()
    np.testing.assert_array_equal(pixel.counts,expected)
    unit=allocate_sampling_plan(logits,mode="tile",tile_width=1,tile_height=1)
    np.testing.assert_array_equal(pixel.counts,unit.counts)
    assert pixel.counts.max() == 63


@pytest.mark.parametrize("mode",["pixel","tile"])
def test_shared_plan_flat_priority_and_capacity(mode):
    for average in (4,63):
        plan=allocate_sampling_plan(np.zeros((7,11)),mode=mode,pilot_spp=2,average_spp=average)
        np.testing.assert_array_equal(plan.counts,np.full((7,11),average))
    with pytest.raises(ValueError): allocate_sampling_plan(np.zeros((7,11)),mode=mode,pilot_spp=4)


@pytest.mark.parametrize("height,width,tile",[(32,48,16),(35,51,16),(1,1,16),(7,11,3)])
@pytest.mark.parametrize("extreme",[False,True])
def test_allocation_accounts_for_edges_pilot_and_capacity(height,width,tile,extreme):
    logits=np.random.default_rng(3).normal(size=(height,width))* (1000 if extreme else 1)
    result=allocate_tiles(logits,tile_width=tile,tile_height=tile,pilot_spp=1,average_spp=4)
    assert result == allocate_tiles(logits,tile_width=tile,tile_height=tile,pilot_spp=1,average_spp=4)
    plan={**result,"width":width,"height":height,"tile_width":tile,"tile_height":tile}
    counts=count_image(plan)
    assert counts.min() >= 1 and counts.max() <= 63
    assert counts.sum() == result["actual_paths"]
    assert 0 <= result["requested_paths"]-result["actual_paths"] < min(tile,width)*min(tile,height)
    assert (counts-1).sum()+width*height == result["actual_paths"]


def test_uniform_logits_and_no_remaining_capacity():
    result=allocate_tiles(np.zeros((33,35)),pilot_spp=2,average_spp=4)
    assert set(result["tile_counts"]) == {4}
    assert result["rounding_shortfall"] == 0
    capped=allocate_tiles(np.zeros((33,35)),average_spp=63)
    assert set(capped["tile_counts"]) == {63}
    for kwargs in [{"pilot_spp":4},{"max_spp":64},{"tile_width":0}]:
        with pytest.raises(ValueError): allocate_tiles(np.zeros((3,3)),**kwargs)


def test_sampler_frame_contract(tmp_path):
    value=np.ones((1,10,3,5),dtype="<f4")
    path=tmp_path/"frame.bin"
    path.write_bytes(struct.pack("<8sII",b"PTFRAME1",5,3)+value.tobytes())
    np.testing.assert_array_equal(read_sampler_frame(path,5,3),value)
    with pytest.raises(ValueError): read_sampler_frame(path,3,5)


def test_sampler_export_matches_original_identity_warp(tmp_path):
    pytest.importorskip("onnx")
    ort=pytest.importorskip("onnxruntime")
    from wavefront_denoiser.joint import JointNTASAD
    from wavefront_denoiser.joint_checkpoint import save_joint_checkpoint,load_joint_checkpoint
    from wavefront_denoiser.sampler_export import export_sampler,StillSamplerExport,OUTPUT_NAME
    from wavefront_denoiser.onnx_export import example_frame,INPUT_NAME
    torch.set_num_threads(1);torch.manual_seed(13)
    checkpoint=tmp_path/"model.pt"
    save_joint_checkpoint(checkpoint,JointNTASAD(denoiser_channels=4,sampler_channels=4))
    out=tmp_path/"export"
    report=export_sampler(checkpoint,out,width=35,height=33)
    assert report == json.loads((out/"manifest.json").read_text())
    frame=example_frame(33,35,seed=111)
    model,_=load_joint_checkpoint(checkpoint)
    session=ort.InferenceSession(str(out/"sampler.onnx"),providers=["CPUExecutionProvider"])
    with torch.inference_mode(): expected=StillSamplerExport(model.sampler).reference(frame).numpy()
    actual=session.run([OUTPUT_NAME],{INPUT_NAME:frame.numpy()})[0]
    np.testing.assert_allclose(actual,expected,atol=3e-4,rtol=3e-4)
    with pytest.raises(FileExistsError): export_sampler(checkpoint,out,width=35,height=33)


def test_dense_positive_spatial_export_matches_nonuniform_counts(tmp_path):
    pytest.importorskip("onnx")
    from wavefront_denoiser.joint import JointNTASAD
    from wavefront_denoiser.joint_checkpoint import save_joint_checkpoint
    from wavefront_denoiser.onnx_export import export_spatial,load_spatial,example_frame,SpatialExport
    torch.set_num_threads(1);torch.manual_seed(14)
    checkpoint=tmp_path/"model.pt"
    save_joint_checkpoint(checkpoint,JointNTASAD(denoiser_channels=4,sampler_channels=4))
    report=export_spatial(checkpoint,tmp_path/"export",width=35,height=33,dense_positive=True)
    assert report["abi"] == "dense-spatial-v2"
    model,_=load_spatial(checkpoint)
    frame=example_frame(33,35)
    buffers=SpatialExport.buffers(frame)
    buffers["sample_count"]=torch.randint(1,64,(1,1,33,35))
    with torch.inference_mode():
        expected=model.denoiser.forward_spatial(buffers).radiance
        actual=model.reference(frame)
    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
    save_joint_checkpoint(checkpoint,JointNTASAD(denoiser_channels=4,sampler_channels=4,reconstruction_version="sample_mass_v1"))
    with pytest.raises(ValueError,match="pixel_mean"):
        export_spatial(checkpoint,tmp_path/"bad",width=35,height=33,dense_positive=True)
