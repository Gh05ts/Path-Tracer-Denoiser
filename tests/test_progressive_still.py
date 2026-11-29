"""Fixed-camera allocation can precede current-pass tracing without a pilot."""
import numpy as np
import pytest
import torch

from wavefront_denoiser.joint import JointNTASAD
from wavefront_denoiser.ntasad_radiance import encode_radiance
from wavefront_denoiser.onnx_export import example_frame
from wavefront_denoiser.temporal_export import TemporalExport
from wavefront_denoiser.temporal_sequence import still_sampler_input,validate_still_cameras


def test_history_only_sampler_matches_trained_static_camera_inputs():
    torch.set_num_threads(1);torch.manual_seed(71)
    model=JointNTASAD(denoiser_channels=4,sampler_channels=4).eval()
    base=example_frame(35,37)
    previous=torch.cat((base,torch.rand(1,6,35,37)),dim=1).numpy()
    history=(base[:,:3]*.6).numpy()
    original=previous.copy()
    packed=still_sampler_input(previous,history)
    np.testing.assert_array_equal(previous,original)
    np.testing.assert_array_equal(packed[:,3:10],previous[:,3:10])
    np.testing.assert_allclose(packed[:,12:15],encode_radiance(torch.from_numpy(history)).numpy(),rtol=2e-6,atol=2e-6)
    guides={'albedo':base[:,3:6],'normal':base[:,6:9],'depth':base[:,9:10],
            'motion':torch.zeros(1,2,35,37),'history_valid':torch.ones(1,1,35,37)}
    with torch.inference_mode():
        expected=model.sampler.predict_logits(guides,torch.from_numpy(history),
            history_available=torch.ones(1,1,35,37,dtype=torch.bool),history_backend='gather')
        actual=TemporalExport(model,'sampler')(torch.from_numpy(packed))
        torch.testing.assert_close(actual,expected,rtol=2e-6,atol=2e-6)
        # No fresh current RGB contributes to the trained sampler's decision.
        packed[:,:3]=1000
        torch.testing.assert_close(TemporalExport(model,'sampler')(torch.from_numpy(packed)),actual,rtol=0,atol=0)
    with pytest.raises(ValueError): still_sampler_input(previous,history[:,:,:-1])


def test_progressive_still_rejects_camera_motion_and_missing_recurrence():
    camera={'position':[0,0,2],'target':[0,0,0]}
    validate_still_cameras([camera,camera.copy(),camera.copy()])
    for frames in [[],[camera],[camera,dict(camera,position=[.1,0,2])]]:
        with pytest.raises(ValueError,match='identical camera'): validate_still_cameras(frames)
