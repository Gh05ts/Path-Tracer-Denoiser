"""Opt-in native temporal ABI, warp, RNG interval, plan, and resume checks."""
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch

from wavefront_denoiser.adaptive_still import run_phase,write_json
from wavefront_denoiser.onnx_export import sha256
from wavefront_denoiser.temporal_sequence import read_history,read_temporal_frame
from wavefront_denoiser.sampling_plan import SamplingPlan
from wavefront_denoiser.temporal_export import export_temporal
from wavefront_denoiser.joint import JointNTASAD
from wavefront_denoiser.joint_checkpoint import save_joint_checkpoint
from wavefront_denoiser.adaptive_model import AdaptiveReconstruction
from wavefront_denoiser.ntasad_radiance import encode_radiance
from wavefront_denoiser.temporal import reproject_history_gather
from test_adaptive_still_gpu import checkpoint_pixels


@pytest.fixture(scope='module')
def temporal_models(tmp_path_factory):
    executable=os.environ.get('PATHTRACER_EXECUTABLE')
    if not executable: pytest.skip('Set PATHTRACER_EXECUTABLE with GPU access')
    from wavefront_denoiser.tensorrt_export import build_engine
    root=tmp_path_factory.mktemp('temporal-engines');torch.set_num_threads(1);torch.manual_seed(82)
    model=JointNTASAD(denoiser_channels=4,sampler_channels=4).eval()
    weights=root/'weights.pt';save_joint_checkpoint(weights,model)
    for kind in ['denoiser','sampler']:
        export_temporal(weights,root/('export-'+kind),width=64,height=64,kind=kind)
        build_engine(root/('export-'+kind),root/(kind+'.plan'),workspace_mib=128)
    return Path(executable).resolve(),root/'denoiser.plan',root/'sampler.plan',model


@pytest.mark.parametrize('persistent',[False,True])
def test_native_temporal_warp_prefix_and_resume(tmp_path,temporal_models,persistent):
    renderer,denoiser,sampler,model=temporal_models
    cwd=Path(__file__).resolve().parents[2]/'Wavefront-Path-Tracer'
    scene=json.loads((cwd/'assets/scenes/prism.json').read_text())
    scene['camera']={'position':[0,0,2.8],'target':[0,0,-.6],'up':[0,1,0],'vertical_fov_degrees':42}
    first_scene=tmp_path/'first.json';write_json(first_scene,scene)
    scene['camera']['position'][0]=.02
    second_scene=tmp_path/'second.json';write_json(second_scene,scene)
    def arguments(path,offset):
        args=['--scene-file',str(path),'--width','64','--height','64','--tile-width','32','--tile-height','32',
              '--samples-per-task','16','--max-depth','8','--rr-start-depth','5','--sample-offset',str(offset),'--no-caustics']
        return args+(['--persistent-wavefront'] if persistent else [])
    first_history=tmp_path/'first/history.bin'
    run_phase(renderer,arguments(first_scene,123),tmp_path,'first',4,denoiser,2,sampler_input=True,cwd=cwd,
        coordinator_extra=['--initialize-history','--history-output',str(first_history)],
        extra_artifacts=['history.bin','history.bin.json'])
    old,metadata=read_history(first_history,64,64)
    sums,counts=checkpoint_pixels(tmp_path/'first/render.checkpoint')
    np.testing.assert_array_equal(old[0].transpose(1,2,0),sums/counts[...,None])
    assert metadata['frame_index']==0
    next_history=tmp_path/'second/history.bin'
    extras=['--history-input',str(first_history),'--history-output',str(next_history)]
    common=arguments(second_scene,8315)
    run_phase(renderer,common,tmp_path,'second',4,denoiser,2,sampler_input=True,cwd=cwd,
        coordinator_extra=extras,extra_artifacts=['history.bin','history.bin.json'])
    packed=read_temporal_frame(tmp_path/'second/sampler-input.bin',64,64)
    assert packed[:,15:16].mean()>.1
    frame=torch.from_numpy(packed)
    previous=torch.from_numpy(old)
    warped,valid=reproject_history_gather(encode_radiance(previous),frame[:,10:12],frame[:,15:16])
    torch.testing.assert_close(frame[:,12:15],warped,rtol=3e-5,atol=3e-5)
    actual,state=read_history(next_history,64,64)
    buffers={'radiance':frame[:,:3],'albedo':frame[:,3:6],'normal':frame[:,6:9],'depth':frame[:,9:10],
             'motion':frame[:,10:12],'history_valid':frame[:,15:16],
             'guide_valid':torch.ones_like(frame[:,:1]),'sample_count':torch.full((1,1,64,64),4,dtype=torch.int64)}
    with torch.inference_mode():
        expected=model.denoiser(buffers,AdaptiveReconstruction(previous,torch.ones_like(frame[:,:1],dtype=torch.bool))).radiance
    np.testing.assert_allclose(actual,expected.numpy(),rtol=5e-4,atol=5e-4)
    assert state['frame_index']==1
    before=next_history.read_bytes();before_meta=Path(str(next_history)+'.json').read_bytes()
    (tmp_path/'second/complete.json').unlink()
    run_phase(renderer,common,tmp_path,'second',4,denoiser,2,sampler_input=True,cwd=cwd,
        coordinator_extra=extras,extra_artifacts=['history.bin','history.bin.json'])
    assert next_history.read_bytes()==before and Path(str(next_history)+'.json').read_bytes()==before_meta
    # A planned prefix at a nonzero frame offset equals uniform rendering.
    run_phase(renderer,common,tmp_path,'pilot',1,denoiser,2,cwd=cwd,
        coordinator_extra=['--history-input',str(first_history)])
    allocation=SamplingPlan('pixel',np.full((64,64),4,dtype=np.uint32),64*64*4)
    plan={'format':'wavefront-adaptive-still-plan','version':2,'inference_mode':'temporal',
        'policy':'pilot_pixel_softmax_v1','sampling_mode':'pixel','width':64,'height':64,'tile_width':32,'tile_height':32,
        'pilot_spp':1,'average_spp':4,'max_spp':63,'pilot_checkpoint':'pilot/render.checkpoint',
        'pilot_sha256':sha256(tmp_path/'pilot/render.checkpoint'),'sampler_sha256':sha256(sampler),
        'denoiser_sha256':sha256(denoiser),'history_sha256':sha256(first_history),
        'history_metadata_sha256':sha256(Path(str(first_history)+'.json')),
        **allocation.write_counts(tmp_path/'flat.counts.bin')}
    path=tmp_path/'flat.json';write_json(path,plan)
    run_phase(renderer,common,tmp_path,'flat',63,denoiser,2,plan=path,cwd=cwd,
        coordinator_extra=['--history-input',str(first_history)])
    actual_rgb,actual_counts=checkpoint_pixels(tmp_path/'flat/render.checkpoint')
    expected_rgb,expected_counts=checkpoint_pixels(tmp_path/'second/render.checkpoint')
    np.testing.assert_array_equal(actual_counts,expected_counts)
    np.testing.assert_allclose(actual_rgb,expected_rgb,rtol=2e-6,atol=2e-6)
    # History-only allocation traces the same full interval with no pilot seed.
    plan.update(policy='history_pixel_softmax_v1',pilot_spp=0)
    del plan['pilot_checkpoint'];del plan['pilot_sha256']
    history_plan=tmp_path/'history-only.json';write_json(history_plan,plan)
    run_phase(renderer,common,tmp_path,'history-only',63,denoiser,2,plan=history_plan,cwd=cwd,
        coordinator_extra=['--history-input',str(first_history)])
    actual_rgb,actual_counts=checkpoint_pixels(tmp_path/'history-only/render.checkpoint')
    np.testing.assert_array_equal(actual_counts,expected_counts)
    np.testing.assert_allclose(actual_rgb,expected_rgb,rtol=2e-6,atol=2e-6)
    (tmp_path/'history-only/complete.json').unlink()
    before=(tmp_path/'history-only/render.checkpoint').read_bytes()
    run_phase(renderer,common,tmp_path,'history-only',63,denoiser,2,plan=history_plan,cwd=cwd,
        coordinator_extra=['--history-input',str(first_history)])
    np.testing.assert_array_equal(checkpoint_pixels(tmp_path/'history-only/render.checkpoint')[0],actual_rgb)
    # Corrupt history is rejected before tasks can be rendered.
    broken=tmp_path/'broken.bin';broken.write_bytes(first_history.read_bytes()+b'x')
    Path(str(broken)+'.json').write_bytes(Path(str(first_history)+'.json').read_bytes())
    result=subprocess.run([str(renderer),*common,'--coordinator','--spp','4','--denoiser-engine',str(denoiser),
        '--history-input',str(broken)],cwd=cwd,text=True,capture_output=True,timeout=30)
    assert result.returncode!=0 and 'History' in result.stderr+result.stdout


@pytest.mark.parametrize('sampling_mode',['pixel','tile'])
def test_progressive_still_runner_final_output_and_resume(tmp_path,temporal_models,sampling_mode):
    from argparse import Namespace
    from wavefront_denoiser.temporal_sequence import render_sequence,read_checkpoint_counts
    renderer,denoiser,sampler,_=temporal_models
    cwd=Path(__file__).resolve().parents[2]/'Wavefront-Path-Tracer'
    camera={'position':[0,0,2.8],'target':[0,0,-.6],'up':[0,1,0],'vertical_fov_degrees':42}
    sequence=tmp_path/'sequence.json'
    write_json(sequence,{'width':64,'height':64,'scene_file':str(cwd/'assets/scenes/prism.json'),
        'frames':[camera]*3,'sample_start':321,'sample_stride':8192,'max_depth':8})
    args=Namespace(renderer=renderer,renderer_cwd=cwd,denoiser_engine=denoiser,sampler_engine=sampler,
        sequence=sequence,output=tmp_path/'still',preview=None,average_spp=4,max_spp=63,
        sampling_mode=sampling_mode,tile_size=32,workers=2,resume=False,progressive_still=True)
    render_sequence(args)
    root=args.output
    report=json.loads((root/'sequence-report.json').read_text())
    cumulative=np.zeros((64,64),dtype=np.uint64)
    for index in range(3):
        frame=root/f'frame_{index:06d}'
        assert not (frame/'pilot').exists() and not (frame/'uniform').exists()
        assert not list(frame.glob('adaptive/*.png'))
        cumulative+=read_checkpoint_counts(frame/'adaptive/render.checkpoint',64,64)
        if index:
            plan=json.loads((frame/'allocation.json').read_text())
            assert plan['pilot_spp']==0 and 'pilot_checkpoint' not in plan
            assert plan['policy']==f'history_{sampling_mode}_softmax_v1'
    np.testing.assert_array_equal(np.load(root/'cumulative-sample-counts.npy'),cumulative)
    assert report['final']['average_spp']==float(cumulative.mean())
    assert report['frames'][0]['role']=='history-preparation'
    assert report['frames'][-1]['role']=='final-render'
    final=(root/'final.png').read_bytes()
    args.resume=True;render_sequence(args)
    assert (root/'final.png').read_bytes()==final
    # Static guides are part of the frozen allocation's recovery contract.
    guides=root/'frame_000000/adaptive/sampler-input.bin'
    guides.write_bytes(guides.read_bytes()+b'corrupt')
    with pytest.raises(ValueError,match='artifacts changed'): render_sequence(args)
