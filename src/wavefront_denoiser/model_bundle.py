"""Package verified temporal engines for the renderer's native --denoise flags.

Engines are resolution/GPU/TensorRT specific. Export and build them with the
existing temporal_export/tensorrt_export commands before packaging.
"""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

from .renderer_runtime import engine_report
from .onnx_export import sha256


def prepare_bundle(denoiser,sampler,output):
    denoiser=Path(denoiser).resolve();sampler=Path(sampler).resolve();output=Path(output)
    d=engine_report(denoiser,'dense-temporal-v1');s=engine_report(sampler,'temporal-sampler-v1')
    if d['checkpoint_sha256']!=s['checkpoint_sha256'] or d['input']['shape']!=s['input']['shape']:
        raise ValueError('Sampler and denoiser must share checkpoint and resolution')
    n,c,h,w=d['input']['shape']
    if n!=1 or c!=16 or min(h,w)<1: raise ValueError('Expected static N16HW temporal engines')
    if output.exists(): raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix=output.name+'.partial-',dir=output.parent))
    try:
        for source,name in [(denoiser,'denoiser.plan'),(sampler,'sampler.plan')]:
            shutil.copyfile(source,staging/name)
            shutil.copyfile(Path(str(source)+'.json'),staging/(name+'.json'))
        manifest={'format':'wavefront-renderer-model','version':1,'width':w,'height':h,
            'checkpoint_sha256':d['checkpoint_sha256'],'denoiser':'denoiser.plan','sampler':'sampler.plan',
            'denoiser_sha256':sha256(staging/'denoiser.plan'),'sampler_sha256':sha256(staging/'sampler.plan')}
        (staging/'model.json').write_text(json.dumps(manifest,indent=2)+'\n')
        staging.rename(output)
        return manifest
    finally:
        if staging.exists(): shutil.rmtree(staging)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--denoiser-engine',type=Path,required=True)
    parser.add_argument('--sampler-engine',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    try: print(json.dumps(prepare_bundle(args.denoiser_engine,args.sampler_engine,args.output),indent=2))
    except (ValueError,OSError) as error: parser.exit(1,f'Model bundle failed: {error}\n')


if __name__=='__main__': main()
