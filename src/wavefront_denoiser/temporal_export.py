"""Dense-positive TensorRT graphs with renderer-prewarped temporal history.

N16HW: linear RGB/albedo, world normal, depth, pixel motion, gamma/log-warped
history RGB, and binary warp validity. History is encoded BEFORE bilinear warp.
The renderer carries linear HDR history; no learned weights are changed.
"""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
import warnings

import numpy as np
import torch
from torch import nn

from .adaptive import _grayscale
from .joint_checkpoint import load_joint_checkpoint
from .ntasad_radiance import encode_radiance,GAMMA,MAX_ENCODED,MAX_RADIANCE
from .onnx_export import example_frame,sha256
from .temporal import reproject_history_gather

INPUT_NAME="frame_temporal_v1"
CHANNELS=["radiance.R","radiance.G","radiance.B","albedo.R","albedo.G","albedo.B",
          "normal.X","normal.Y","normal.Z","depth","motion.X","motion.Y",
          "warped_history_encoded.R","warped_history_encoded.G","warped_history_encoded.B","warp_valid"]


def example_temporal_frame(height,width,seed=73):
    frame=example_frame(height,width,seed)
    generator=torch.Generator().manual_seed(seed+1)
    history=frame[:,:3].flip(-1)*.7
    motion=torch.rand((1,2,height,width),generator=generator)*4-2
    mask=(torch.rand((1,1,height,width),generator=generator)>.15).to(frame.dtype)
    warped,valid=reproject_history_gather(encode_radiance(history),motion,mask)
    return torch.cat((frame,motion,warped,valid.to(frame.dtype)),dim=1)


class TemporalExport(nn.Module):
    def __init__(self,joint,kind):
        super().__init__()
        if kind not in ("denoiser","sampler"): raise ValueError("Unknown temporal network")
        self.kind=kind
        self.network=joint.denoiser if kind=="denoiser" else joint.sampler

    def forward(self,frame):
        warped=frame[:,12:15]
        if self.kind=="sampler":
            features=torch.cat((_grayscale(frame[:,3:6]),frame[:,6:10],frame[:,10:12],_grayscale(warped)),dim=1)
            return self.network.logits_from_features(features)
        one=torch.ones_like(frame[:,:1])
        buffers={"radiance":frame[:,:3],"albedo":frame[:,3:6],"normal":frame[:,6:9],
                 "depth":frame[:,9:10],"motion":frame[:,10:12],"sample_count":one.to(torch.int64)}
        encoded=self.network.reconstruct_prewarped(buffers,encode_radiance(frame[:,:3]),warped,frame[:,15:16]>.5).radiance
        return (torch.exp(encoded.clamp(0,MAX_ENCODED).pow(GAMMA))-1).clamp(0,MAX_RADIANCE)


@torch.inference_mode()
def export_temporal(checkpoint,output,*,width,height,kind="denoiser"):
    if any(type(v) is not int or v<1 for v in (width,height)): raise ValueError("Invalid export dimensions")
    output=Path(output)
    if output.exists(): raise FileExistsError(output)
    import onnx
    import onnxruntime as ort
    joint,payload=load_joint_checkpoint(checkpoint)
    if payload["parameter_dtype"]!="float32" or joint.denoiser.reconstruction_version!="pixel_mean_v2":
        raise ValueError("Temporal dense-positive export requires FP32 pixel_mean_v2 weights")
    model=TemporalExport(joint,kind).eval()
    output_name="denoised_linear_v1" if kind=="denoiser" else "sample_logits_v1"
    abi="dense-temporal-v1" if kind=="denoiser" else "temporal-sampler-v1"
    output.parent.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix=output.name+".partial-",dir=output.parent))
    try:
        frame=example_temporal_frame(height,width)
        path=staging/(kind+".onnx")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",torch.jit.TracerWarning)
            torch.onnx.export(model,(frame,),path,input_names=[INPUT_NAME],output_names=[output_name],
                              dynamo=False,opset_version=17,external_data=False)
        graph=onnx.load(path)
        onnx.helper.set_model_props(graph,{"wavefront.abi":abi,"wavefront.checkpoint_sha256":sha256(checkpoint)})
        onnx.checker.check_model(graph,full_check=True);onnx.save(graph,path)
        options=ort.SessionOptions();options.intra_op_num_threads=4
        session=ort.InferenceSession(str(path),sess_options=options,providers=["CPUExecutionProvider"])
        checks=[]
        for name,value in [("motion_history",frame),("reset",torch.cat((frame[:,:12],torch.zeros_like(frame[:,12:])),1)),
                           ("black",torch.zeros_like(frame))]:
            expected=model(value).numpy();actual=session.run([output_name],{INPUT_NAME:value.numpy()})[0]
            np.testing.assert_allclose(actual,expected,rtol=3e-4,atol=3e-4)
            checks.append({"case":name,"max_abs_error":float(np.abs(actual-expected).max())})
        report={"format":"wavefront-denoiser-onnx" if kind=="denoiser" else "wavefront-sampler-onnx",
            "version":1,"abi":abi,"opset":17,"epoch":payload["epoch"],"checkpoint_sha256":sha256(checkpoint),
            "onnx":path.name,"onnx_sha256":sha256(path),
            "input":{"name":INPUT_NAME,"shape":[1,16,height,width],"dtype":"float32","layout":"NCHW","channels":CHANNELS},
            "output":{"name":output_name,"shape":[1,3 if kind=="denoiser" else 1,height,width],"dtype":"float32","layout":"NCHW"},
            "requirements":{"sampling":"dense_positive_pixel_means","history":"encode_then_bilinear_warp_v1","warp_valid":"binary"},
            "verification":{"cases":checks}}
        (staging/"manifest.json").write_text(json.dumps(report,indent=2)+"\n")
        staging.rename(output)
        return report
    finally:
        if staging.exists(): shutil.rmtree(staging)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path);parser.add_argument("output",type=Path)
    parser.add_argument("--width",type=int,required=True);parser.add_argument("--height",type=int,required=True)
    parser.add_argument("--kind",choices=("denoiser","sampler"),default="denoiser")
    args=parser.parse_args()
    torch.set_num_threads(4)
    print(json.dumps(export_temporal(args.checkpoint,args.output,width=args.width,height=args.height,kind=args.kind),indent=2))


if __name__=="__main__": main()
