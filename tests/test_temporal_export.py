import numpy as np
import pytest
import torch

from wavefront_denoiser.joint import JointNTASAD
from wavefront_denoiser.adaptive_model import AdaptiveReconstruction
from wavefront_denoiser.ntasad_radiance import encode_radiance,decode_radiance
from wavefront_denoiser.temporal import reproject_available_history
from wavefront_denoiser.temporal_export import TemporalExport,export_temporal,INPUT_NAME
from wavefront_denoiser.onnx_export import example_frame


@pytest.mark.parametrize("history_valid",[False,True])
def test_prewarped_export_matches_original_recurrent_networks(history_valid):
    torch.set_num_threads(1);torch.manual_seed(32)
    model=JointNTASAD(denoiser_channels=4,sampler_channels=4).eval()
    base=example_frame(35,37)
    history=base[:,:3].flip(-1)*.6
    motion=torch.rand((1,2,35,37))*4-2
    mask=(torch.rand((1,1,35,37))>.2).float() if history_valid else torch.zeros((1,1,35,37))
    valid=torch.ones_like(mask,dtype=torch.bool)
    warped,available=reproject_available_history(encode_radiance(history),motion,mask,valid,backend="gather")
    packed=torch.cat((base,motion,warped,available.float()),1)
    buffers={"radiance":base[:,:3],"albedo":base[:,3:6],"normal":base[:,6:9],"depth":base[:,9:10],
        "motion":motion,"history_valid":mask,"guide_valid":torch.ones_like(mask),
        "sample_count":torch.randint(1,64,(1,1,35,37))}
    with torch.inference_mode():
        expected=model.denoiser._step(buffers,AdaptiveReconstruction(encode_radiance(history),valid)).radiance
        actual=TemporalExport(model,"denoiser")(packed)
        torch.testing.assert_close(actual,decode_radiance(expected),rtol=1e-5,atol=1e-5)
        logits=model.sampler.predict_logits(buffers,history,history_available=valid,history_backend="gather")
        torch.testing.assert_close(TemporalExport(model,"sampler")(packed),logits,rtol=1e-6,atol=1e-6)


@pytest.mark.parametrize("kind",["denoiser","sampler"])
def test_temporal_onnx_export(tmp_path,kind):
    ort=pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from wavefront_denoiser.joint_checkpoint import save_joint_checkpoint
    from wavefront_denoiser.temporal_export import example_temporal_frame
    torch.set_num_threads(1);torch.manual_seed(35)
    model=JointNTASAD(denoiser_channels=4,sampler_channels=4).eval()
    checkpoint=tmp_path/"weights.pt";save_joint_checkpoint(checkpoint,model)
    report=export_temporal(checkpoint,tmp_path/"export",width=37,height=35,kind=kind)
    frame=example_temporal_frame(35,37)
    session=ort.InferenceSession(str(tmp_path/"export"/(kind+".onnx")),providers=["CPUExecutionProvider"])
    actual=session.run([report["output"]["name"]],{INPUT_NAME:frame.numpy()})[0]
    with torch.inference_mode(): expected=TemporalExport(model,kind)(frame).numpy()
    np.testing.assert_allclose(actual,expected,rtol=3e-4,atol=3e-4)


def test_temporal_reset_matches_existing_spatial_fallback():
    from wavefront_denoiser.onnx_export import SpatialExport
    torch.set_num_threads(1);torch.manual_seed(29)
    model=JointNTASAD(denoiser_channels=4,sampler_channels=4).eval()
    frame=example_frame(35,37)
    reset=torch.cat((frame,torch.zeros_like(frame[:,:6])),1)
    with torch.inference_mode():
        torch.testing.assert_close(TemporalExport(model,"denoiser")(reset),SpatialExport(model.denoiser)(frame),rtol=1e-6,atol=1e-6)
