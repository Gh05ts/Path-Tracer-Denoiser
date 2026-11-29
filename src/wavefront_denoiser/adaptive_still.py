"""Legacy pilot-guided comparison tool; normal denoising uses native --denoise.

Uses the renderer's coordinator/task/worker path even for one local GPU. Pilot
sums seed refinement; its sample indices are never traced again. No temporal
denoising or motion sequence is enabled. The original checkpoint is unchanged.
"""

import argparse
import json
import struct
from pathlib import Path

import numpy as np

from .onnx_export import sha256, INPUT_NAME
from .sampling_plan import allocate_sampling_plan, read_count_map


def read_sampler_frame(path, width, height):
    data=Path(path).read_bytes()
    if len(data) != 16+10*width*height*4 or struct.unpack("<8sII",data[:16]) != (b"PTFRAME1",width,height):
        raise ValueError("Invalid renderer sampler frame")
    frame=np.frombuffer(data, dtype="<f4",offset=16).reshape(1,10,height,width).copy()
    if not np.isfinite(frame).all() or (frame[:,:6] < 0).any() or (frame[:,9:] < 0).any():
        raise ValueError("Invalid sampler frame values")
    return frame


from .renderer_runtime import write_json,engine_report,checkpoint_complete,run_phase


def render(args):
    renderer=args.renderer.resolve();denoiser=args.denoiser_engine.resolve();sampler=args.sampler_engine.resolve()
    spatial_report=engine_report(denoiser,"dense-spatial-v2")
    sampler_report=engine_report(sampler,"still-sampler-v1")
    if spatial_report["checkpoint_sha256"] != sampler_report["checkpoint_sha256"] or \
            spatial_report["input"]["shape"] != sampler_report["input"]["shape"]:
        raise ValueError("Sampler and denoiser must come from the same checkpoint and resolution")
    _,_,height,width=spatial_report["input"]["shape"]
    if not 1 <= args.pilot_spp < args.average_spp <= args.max_spp <= 63 or args.workers < 1:
        raise ValueError("Require 1 <= pilot < average <= max <= 63 and positive workers")
    if not 1 <= args.tile_size <= 4096: raise ValueError("Invalid tile size")
    scene_args=["--scene-file",str(args.scene_file.resolve())] if args.scene_file else ["--scene",args.scene]
    common=[*scene_args,"--width",str(width),"--height",str(height),"--no-caustics",
            "--tile-width",str(args.tile_size),"--tile-height",str(args.tile_size),"--samples-per-task","16"]
    if args.persistent_wavefront: common.append("--persistent-wavefront")
    root=args.output.resolve()
    cwd=args.renderer_cwd.resolve()
    configuration={"format":"wavefront-adaptive-still-run","version":2,"renderer_sha256":sha256(renderer),
        "denoiser_sha256":sha256(denoiser),"sampler_sha256":sha256(sampler),"common_arguments":common,
        "scene_manifest_sha256":sha256(args.scene_file) if args.scene_file else None,
        "pilot_spp":args.pilot_spp,"average_spp":args.average_spp,"max_spp":args.max_spp,
        "sampling_mode":args.sampling_mode,
        "uniform_comparison":args.uniform_comparison,"renderer_cwd":str(cwd)}
    if root.exists():
        if not args.resume: raise FileExistsError(f"Use a new output directory or --resume: {root}")
        if json.loads((root/"run.json").read_text()) != configuration:
            raise ValueError("Resume configuration/model/renderer changed")
    else:
        root.mkdir(parents=True)
        write_json(root/"run.json",configuration)
    print("Rendering/resuming pilot",flush=True)
    run_phase(renderer,common,root,"pilot",args.pilot_spp,denoiser,args.workers,sampler_input=True,cwd=cwd)
    plan_path=root/"allocation.json"
    if plan_path.exists():
        if sha256(plan_path) != (root/"allocation.sha256").read_text().strip():
            raise ValueError("Frozen allocation changed")
        plan=json.loads(plan_path.read_text())
    else:
        import tensorrt as trt
        from .tensorrt_export import infer
        frame=read_sampler_frame(root/"pilot/sampler-input.bin",width,height)
        runtime=trt.Runtime(trt.Logger(trt.Logger.WARNING))
        engine=runtime.deserialize_cuda_engine(sampler.read_bytes())
        if engine is None: raise RuntimeError("Cannot load sampler engine")
        logits=infer(engine,frame,input_name=INPUT_NAME,output_name="sample_logits_v1")[0,0]
        np.save(root/"sampler-logits.npy",logits)
        allocation=allocate_sampling_plan(logits,mode=args.sampling_mode,
            tile_width=args.tile_size,tile_height=args.tile_size,
            pilot_spp=args.pilot_spp,average_spp=args.average_spp,max_spp=args.max_spp)
        plan={"format":"wavefront-adaptive-still-plan","version":2,
              "sampling_mode":args.sampling_mode,"policy":f"pilot_{args.sampling_mode}_softmax_v1",
              "width":width,"height":height,"tile_width":args.tile_size,"tile_height":args.tile_size,
              "pilot_spp":args.pilot_spp,"average_spp":args.average_spp,"max_spp":args.max_spp,
              "pilot_checkpoint":"pilot/render.checkpoint","pilot_sha256":sha256(root/"pilot/render.checkpoint"),
              "sampler_sha256":sha256(sampler),"denoiser_sha256":sha256(denoiser),
              **allocation.write_counts(root/"allocation.counts.bin")}
        write_json(plan_path,plan)
        (root/"allocation.sha256").write_text(sha256(plan_path)+"\n")
    counts=read_count_map(plan,plan_path)
    print(f"Frozen {args.sampling_mode} allocation: {plan['actual_paths']} paths including pilot; SPP {counts.min()}..{counts.max()}",flush=True)
    run_phase(renderer,common,root,"adaptive",args.max_spp,denoiser,args.workers,plan=plan_path,cwd=cwd)
    if args.uniform_comparison:
        print("Rendering/resuming uniform comparison",flush=True)
        run_phase(renderer,common,root,"uniform",args.average_spp,denoiser,args.workers,cwd=cwd)
    from PIL import Image,ImageDraw
    np.save(root/"sample-counts.npy",counts)
    normalized=np.log1p(counts)/np.log1p(args.max_spp)
    colors=np.stack((normalized,normalized**2,1-normalized),axis=-1)
    Image.fromarray((255*colors).astype(np.uint8)).save(root/"sample-counts.png")
    for name in ("pilot","adaptive","uniform"):
        for source in (root/name).glob("*.ppm"):
            with Image.open(source) as im: im.save(source.with_suffix(".png"))
    if args.uniform_comparison:
        canvas=Image.new("RGB",(width*3,height+28),"#191919");draw=ImageDraw.Draw(canvas)
        for index,(path,label) in enumerate([("uniform/noisy.png",f"Uniform raw {args.average_spp} SPP"),
                ("uniform/denoised.png","Uniform + denoiser"),("adaptive/denoised.png",f"{args.sampling_mode.title()} adaptive + denoiser")]):
            with Image.open(root/path) as im: canvas.paste(im,(index*width,28))
            draw.text((index*width+8,8),label,fill="white")
        canvas.save(root/"comparison.png")
    print(f"Saved adaptive output and count map to {root}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renderer",type=Path,required=True)
    parser.add_argument("--renderer-cwd",type=Path,default=Path.cwd(),help="Renderer checkout (scene manifest search directory)")
    parser.add_argument("--denoiser-engine",type=Path,required=True)
    parser.add_argument("--sampler-engine",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    scene=parser.add_mutually_exclusive_group()
    scene.add_argument("--scene",default="cornell");scene.add_argument("--scene-file",type=Path)
    parser.add_argument("--pilot-spp",type=int,default=1)
    parser.add_argument("--average-spp",type=int,default=4)
    parser.add_argument("--max-spp",type=int,default=63)
    parser.add_argument("--sampling-mode",choices=("tile","pixel"),default="tile")
    parser.add_argument("--tile-size","--work-tile-size",dest="tile_size",type=int,default=16,
                        help="Spatial work batching; also allocation granularity in tile mode")
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--uniform-comparison",action="store_true")
    parser.add_argument("--persistent-wavefront",action="store_true")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    try: render(args)
    except (ValueError,OSError,RuntimeError) as error: parser.exit(1,f"Adaptive still failed: {error}\n")


if __name__ == "__main__":
    main()
