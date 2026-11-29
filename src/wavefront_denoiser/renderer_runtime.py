"""Shared native-renderer phase execution, verified engines, and checkpoint I/O."""
import json
import socket
import struct
import subprocess
import time

from .onnx_export import sha256


def write_json(path, data):
    temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(data,indent=2)+"\n")
    temporary.replace(path)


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


def run_phase(renderer, common, root, name, spp, denoiser, workers, *, plan=None, sampler_input=False, cwd=None,
              coordinator_extra=None,extra_artifacts=None):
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
    coordinator_args += list(coordinator_extra or [])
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
        files += list(extra_artifacts or [])
        write_json(stamp,{file:sha256(out/file) for file in files})
    finally:
        for process in processes:
            if process.poll() is None: process.terminate()
        for process in processes:
            try: process.wait(timeout=5)
            except subprocess.TimeoutExpired: process.kill();process.wait()
        for log in logs: log.close()
