"""Export a joint checkpoint's sampler for pilot-guided still rendering.

This is an experimental inference policy: spatially denoised pilot radiance
replaces temporal history, with zero motion and identity correspondence.
"""

import argparse
import json
from pathlib import Path
import tempfile
import shutil
import warnings

import numpy as np
import torch
from torch import nn

from .adaptive import _grayscale
from .joint_checkpoint import load_joint_checkpoint
from .ntasad_radiance import encode_radiance
from .onnx_export import INPUT_NAME, CHANNELS, example_frame, sha256

OUTPUT_NAME = "sample_logits_v1"


class StillSamplerExport(nn.Module):
    def __init__(self, sampler):
        super().__init__()
        self.sampler = sampler

    def forward(self, frame):
        features = torch.cat((_grayscale(frame[:, 3:6]), frame[:, 6:9], frame[:, 9:10],
                              torch.zeros_like(frame[:, :2]),
                              _grayscale(encode_radiance(frame[:, :3]))), dim=1)
        return self.sampler.logits_from_features(features)

    def reference(self, frame):
        guides = {"albedo": frame[:, 3:6], "normal": frame[:, 6:9], "depth": frame[:, 9:10],
                  "motion": torch.zeros_like(frame[:, :2]), "history_valid": torch.ones_like(frame[:, :1])}
        return self.sampler.predict_logits(guides, frame[:, :3], history_backend="gather")


@torch.inference_mode()
def export_sampler(checkpoint, output, *, width, height):
    if any(type(v) is not int or v < 1 for v in (width, height)):
        raise ValueError("Invalid export dimensions")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    import onnx
    import onnxruntime as ort

    joint, payload = load_joint_checkpoint(checkpoint)
    if payload["parameter_dtype"] != "float32":
        raise ValueError("Renderer export requires float32 checkpoint weights")
    model = StillSamplerExport(joint.sampler).eval()
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output.name + ".partial-", dir=output.parent))
    try:
        path = staging / "sampler.onnx"
        frame = example_frame(height, width)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", torch.jit.TracerWarning)
            torch.onnx.export(model, (frame,), path, input_names=[INPUT_NAME], output_names=[OUTPUT_NAME],
                              dynamo=False, opset_version=17, external_data=False)
        graph = onnx.load(path)
        onnx.helper.set_model_props(graph, {"wavefront.abi": "still-sampler-v1",
                                          "wavefront.checkpoint_sha256": sha256(checkpoint)})
        onnx.checker.check_model(graph, full_check=True)
        onnx.save(graph, path)
        options = ort.SessionOptions(); options.intra_op_num_threads = 4
        session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        checks = []
        for name, value in (("hdr", frame), ("black", torch.zeros_like(frame)),
                            ("alternate", example_frame(height, width, seed=104))):
            expected = model.reference(value).numpy()
            actual = session.run([OUTPUT_NAME], {INPUT_NAME: value.numpy()})[0]
            np.testing.assert_allclose(actual, expected, rtol=3e-4, atol=3e-4)
            checks.append({"case": name, "max_abs_error": float(np.abs(actual-expected).max())})
        manifest = {"format": "wavefront-sampler-onnx", "version": 1, "abi": "still-sampler-v1", "opset": 17,
                    "checkpoint_sha256": sha256(checkpoint), "onnx_sha256": sha256(path),
                    "input": {"name": INPUT_NAME, "dtype": "float32", "layout": "NCHW", "shape": [1,10,height,width],
                              "channels": ["pilot_denoised." + c for c in CHANNELS[:3]] + CHANNELS[3:]},
                    "output": {"name": OUTPUT_NAME, "dtype": "float32", "layout": "NCHW", "shape": [1,1,height,width]},
                    "policy": "spatial_pilot_identity_warp_v1", "verification": {"cases": checks}}
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)
        return manifest
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path); parser.add_argument("output", type=Path)
    parser.add_argument("--width", type=int, required=True); parser.add_argument("--height", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    print(json.dumps(export_sampler(args.checkpoint, args.output, width=args.width, height=args.height), indent=2))


if __name__ == "__main__":
    main()
