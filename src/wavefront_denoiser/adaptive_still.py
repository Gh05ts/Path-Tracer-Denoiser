"""Pilot-guided tile or pixel adaptive rendering with resumable phases.

Uses the renderer's coordinator/task/worker path even for one local GPU. Pilot
sums seed refinement; its sample indices are never traced again. No temporal
denoising or motion sequence is enabled. The original checkpoint is unchanged.
"""

import argparse
import json
import socket
import struct
import subprocess
import time
from pathlib import Path

import numpy as np

from .onnx_export import sha256, INPUT_NAME
from .sampling_plan import allocate_sampling_plan, read_count_map


def write_json(path, data):
    temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(data,indent=2)+"\n")
    temporary.replace(path)


def read_sampler_frame(path, width, height):
    data=Path(path).read_bytes()
    if len(data) != 16+10*width*height*4 or struct.unpack("<8sII",data[:16]) != (b"PTFRAME1",width,height):
        raise ValueError("Invalid renderer sampler frame")
    frame=np.frombuffer(data, dtype="<f4",offset=16).reshape(1,10,height,width).copy()
    if not np.isfinite(frame).all() or (frame[:,:6] < 0).any() or (frame[:,9:] < 0).any():
        raise ValueError("Invalid sampler frame values")
    return frame


def engine_report(path, abi):
    report=json.loads(path.with_suffix(path.suffix+".json").read_text())
    if report.get("abi") != abi or report.get("engine_sha256") != sha256(path):
        raise ValueError(f"Expected a verified {abi} engine: {path}")
    return report


def checkpoint_complete(path):
    """Connection hint only; the renderer still validates the checkpoint itself."""
    if not path.exists(): return False
    with path.open("rb") as stream:
        data=stream.read(88)
        if len(data) != 88: return False
        header=struct.unpack("<8sIIQ6I5Q",data)
        if header[:3] != (b"PTDIST1\0",1,88): return False
        pixels,tasks,payload=header[11:14]
        if pixels != header[4]*header[5] or payload != 16*pixels+tasks or path.stat().st_size != 88+payload:
            return False
        stream.seek(88+16*pixels)
        return stream.read(tasks) == b"\x01"*tasks


def run_phase(renderer, common, root, name, spp, denoiser, workers, *, plan=None, sampler_input=False, cwd=None):
    out=root/name
    out.mkdir(exist_ok=True)
    checkpoint=out/"render.checkpoint"
    stamp=out/"complete.json"
    if stamp.exists():
        hashes=json.loads(stamp.read_text())
        if any(not (out/file).is_file() or sha256(out/file) != digest for file,digest in hashes.items()):
            raise ValueError(f"Completed {name} artifacts changed")
        return
    with socket.socket() as probe:
        probe.bind(("127.0.0.1",0));port=str(probe.getsockname()[1])
    render_args=[str(renderer),*common,"--spp",str(spp)]
    if plan: render_args += ["--sample-plan",str(plan)]
    coordinator_args=[*render_args,"--coordinator","--listen-host","127.0.0.1","--listen-port",port,
                      "--distributed-checkpoint",str(checkpoint),"--output",str(out/"noisy.ppm"),
                      "--denoiser-engine",str(denoiser),"--denoised-output",str(out/"denoised.ppm")]
    if sampler_input: coordinator_args += ["--sampler-input",str(out/"sampler-input.bin")]
    if checkpoint.exists(): coordinator_args += ["--resume"]
    need_workers=not checkpoint_complete(checkpoint)
    processes=[];logs=[]
    try:
        logs.append((out/"coordinator.log").open("w"))
        coordinator=subprocess.Popen(coordinator_args,stdout=logs[-1],stderr=subprocess.STDOUT,cwd=cwd)
        processes.append(coordinator)
        deadline=time.monotonic()+60
        while coordinator.poll() is None:
            try:
                with socket.create_connection(("127.0.0.1",int(port)),timeout=.2): pass
                break
            except OSError:
                if time.monotonic() >= deadline: raise RuntimeError("Coordinator startup timed out")
                time.sleep(.05)
        if coordinator.poll() is None and need_workers:
            for index in range(workers):
                logs.append((out/f"worker-{index}.log").open("w"))
                processes.append(subprocess.Popen([*render_args,"--worker","--worker-id",f"local-{index}",
                    "--coordinator-host","127.0.0.1","--coordinator-port",port],stdout=logs[-1],stderr=subprocess.STDOUT,cwd=cwd))
        while coordinator.poll() is None:
            if any(process.poll() not in (None,0) for process in processes[1:]):
                raise RuntimeError(f"{name} worker failed; inspect {out}")
            time.sleep(.1)
        if coordinator.returncode:
            raise RuntimeError(f"{name} coordinator failed; inspect {out/'coordinator.log'}")
        for process in processes[1:]:
            if process.wait(timeout=30): raise RuntimeError(f"{name} worker failed")
        files=["render.checkpoint","noisy.ppm","denoised.ppm"]
        if sampler_input: files.append("sampler-input.bin")
        write_json(stamp,{file:sha256(out/file) for file in files})
    finally:
        for process in processes:
            if process.poll() is None: process.terminate()
        for process in processes:
            try: process.wait(timeout=5)
            except subprocess.TimeoutExpired: process.kill();process.wait()
        for log in logs: log.close()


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
