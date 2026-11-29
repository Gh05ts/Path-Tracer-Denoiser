"""Native full-model presets, allocation parity, distributed continuation, resume."""
import json
import os
from pathlib import Path
import socket
import subprocess
import time

import numpy as np
import pytest
import torch

from test_temporal_renderer_gpu import temporal_models
from wavefront_denoiser.model_bundle import prepare_bundle
from wavefront_denoiser.temporal_sequence import read_checkpoint_counts,read_history,read_temporal_frame,still_sampler_input
from wavefront_denoiser.temporal_export import TemporalExport
from wavefront_denoiser.sampling_plan import allocate_sampling_plan,read_count_map


@pytest.fixture(scope='module')
def native_models(tmp_path_factory,temporal_models):
    renderer,denoiser,sampler,model=temporal_models
    directory=tmp_path_factory.mktemp('native-bundle')/'64x64'
    prepare_bundle(denoiser,sampler,directory)
    return renderer,directory,model


def arguments(root,bundle,flag):
    return ['--scene','prism','--width','64','--height','64','--tile-width','32','--tile-height','32',
        '--max-depth','8','--rr-start-depth','5','--rng','pcg32','--no-caustics',flag,
        '--denoise-model',str(bundle),'--denoise-state',str(root),'--output',str(root.parent/(root.name+'.ppm'))]


@pytest.mark.parametrize('flag,spp,passes,mode',[('--denoise',4,2,'pixel'),('--denoise-mid',4,4,'pixel'),
    ('--denoise-high',8,4,'pixel'),('--denoise',4,2,'tile'),('--denoise',4,2,'uniform')])
def test_native_denoise_presets_and_resume(tmp_path,native_models,flag,spp,passes,mode):
    renderer,bundle,model=native_models
    cwd=Path(__file__).resolve().parents[2]/'Wavefront-Path-Tracer'
    root=tmp_path/'render-state';args=arguments(root,bundle,flag)+['--denoise-sampling',mode]
    result=subprocess.run([str(renderer),*args],cwd=cwd,capture_output=True,text=True,timeout=90)
    assert result.returncode==0,result.stdout+result.stderr
    report=json.loads((root/'result.json').read_text())
    assert len(report['passes'])==passes
    cumulative=np.zeros((64,64),dtype=np.uint64)
    for index in range(passes):
        frame=root/f'pass-{index}'
        counts=read_checkpoint_counts(frame/'render.checkpoint',64,64)
        cumulative+=counts
        assert counts.min()>=1 and counts.max()<=63
        if mode!='tile': assert int(counts.sum())==64*64*spp
        assert not (frame/'pilot').exists()
        if index:
            plan=json.loads((frame/'allocation.json').read_text())
            assert plan['pilot_spp']==0 and 'pilot_checkpoint' not in plan
            np.testing.assert_array_equal(counts,read_count_map(plan,frame/'allocation.json'))
        if mode=='uniform' or index==0: np.testing.assert_array_equal(counts,spp)
    assert report['average_spp']==float(cumulative.mean())
    # Native coordinator reconstruction matches the full model on saved native inputs.
    packed=read_temporal_frame(root/f'pass-{passes-1}/sampler-input.bin',64,64)
    history,_=read_history(root/f'pass-{passes-1}/history.bin',64,64)
    with torch.inference_mode(): expected=TemporalExport(model,'denoiser')(torch.from_numpy(packed)).numpy()
    np.testing.assert_allclose(history,expected,rtol=5e-4,atol=5e-4)
    if mode=='pixel':
        first=read_temporal_frame(root/'pass-0/sampler-input.bin',64,64)
        previous,_=read_history(root/'pass-0/history.bin',64,64)
        with torch.inference_mode(): logits=TemporalExport(model,'sampler')(torch.from_numpy(still_sampler_input(first,previous))).numpy()[0,0]
        expected_counts=allocate_sampling_plan(logits,mode='pixel',average_spp=spp).counts
        actual_counts=read_checkpoint_counts(root/'pass-1/render.checkpoint',64,64)
        np.testing.assert_array_equal(actual_counts,expected_counts)
    output=root.parent/(root.name+'.ppm');before=output.read_bytes()
    result=subprocess.run([str(renderer),*args,'--resume'],cwd=cwd,capture_output=True,text=True,timeout=90)
    assert result.returncode==0,result.stdout+result.stderr
    assert output.read_bytes()==before


def test_distributed_per_pixel_denoise_passes(tmp_path,native_models):
    renderer,bundle,_=native_models;cwd=Path(__file__).resolve().parents[2]/'Wavefront-Path-Tracer'
    with socket.socket() as probe: probe.bind(('127.0.0.1',0));port=probe.getsockname()[1]
    root=tmp_path/'distributed-state'
    args=arguments(root,bundle,'--denoise-mid')+['--coordinator','--listen-host','127.0.0.1','--listen-port',str(port)]
    processes=[];streams=[]
    try:
        log=tmp_path/'coordinator.log';streams.append(log.open('w'))
        coordinator=subprocess.Popen([str(renderer),*args],cwd=cwd,stdout=streams[-1],stderr=subprocess.STDOUT);processes.append(coordinator)
        deadline=time.monotonic()+30
        while 'listening on' not in log.read_text():
            assert coordinator.poll() is None,log.read_text()
            assert time.monotonic()<deadline,log.read_text()
            time.sleep(.1)
        for i in range(2):
            streams.append((tmp_path/f'worker-{i}.log').open('w'))
            processes.append(subprocess.Popen([str(renderer),'--scene','prism','--worker','--worker-id',f'worker-{i}',
                '--coordinator-host','127.0.0.1','--coordinator-port',str(port),'--asset-cache',str(tmp_path/f'cache-{i}')],
                cwd=cwd,stdout=streams[-1],stderr=subprocess.STDOUT))
        assert coordinator.wait(timeout=120)==0,log.read_text()
        for i,worker in enumerate(processes[1:]): assert worker.wait(timeout=15)==0,(tmp_path/f'worker-{i}.log').read_text()
        report=json.loads((root/'result.json').read_text())
        assert report['average_spp']==16 and all(p['counts_verified'] for p in report['passes'])
        for i in range(2):
            text=(tmp_path/f'worker-{i}.log').read_text()
            assert 'Waiting for next denoise pass' in text
            assert list((tmp_path/f'cache-{i}/sampling-plans').glob('*/allocation.json'))
        output=root.parent/(root.name+'.ppm');before=output.read_bytes()
        resumed=subprocess.run([str(renderer),*args,'--resume'],cwd=cwd,capture_output=True,text=True,timeout=45)
        assert resumed.returncode==0,resumed.stdout+resumed.stderr
        assert output.read_bytes()==before
    finally:
        for process in processes:
            if process.poll() is None: process.terminate()
        for process in processes:
            try: process.wait(timeout=5)
            except subprocess.TimeoutExpired: process.kill();process.wait()
        for stream in streams: stream.close()


def test_normal_render_does_not_load_the_model(tmp_path,native_models):
    renderer,_,_=native_models;cwd=Path(__file__).resolve().parents[2]/'Wavefront-Path-Tracer'
    output=tmp_path/'raw.ppm'
    result=subprocess.run([str(renderer),'--scene','prism','--width','64','--height','64','--spp','4',
        '--output',str(output),'--checkpoint',str(tmp_path/'raw.checkpoint')],
        cwd=cwd,capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr
    assert output.exists() and not Path(str(output)+'.denoise-state').exists()
    assert 'Denoise pass' not in result.stdout
