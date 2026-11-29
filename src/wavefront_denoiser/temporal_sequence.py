"""Resumable native-renderer/TensorRT temporal sampling and reconstruction.

Frame zero initializes from uniform noisy RGB. Subsequent frames sample from
warped previous denoised HDR, reuse a one-SPP pilot exactly once, and carry
independent adaptive/uniform histories. No PyTorch preview generation is used.
--progressive-still instead reuses static guides and previous reconstruction to
allocate each whole pass without a new pilot, and publishes only final.png.
"""
import argparse
import json
from pathlib import Path
import shutil
import struct

import numpy as np

from .renderer_runtime import checkpoint_complete,engine_report,run_phase,write_json
from .onnx_export import sha256
from .sampling_plan import allocate_sampling_plan,read_count_map
from .preview import display_rgb


def read_temporal_frame(path,width,height):
    data=Path(path).read_bytes()
    if len(data)!=16+16*width*height*4 or struct.unpack('<8sII',data[:16])!=(b'PTFRAME2',width,height):
        raise ValueError('Invalid temporal frame header/size')
    frame=np.frombuffer(data,dtype='<f4',offset=16).reshape(1,16,height,width).copy()
    if (not np.isfinite(frame).all() or (frame[:,:6]<0).any() or (frame[:,9:10]<0).any()
            or (frame[:,12:15]<0).any() or not np.isin(frame[:,15:16],[0,1]).all()):
        raise ValueError('Invalid temporal frame values')
    return frame


def read_history(path,width,height):
    path=Path(path);metadata=json.loads(Path(str(path)+'.json').read_text())
    if (metadata.get('format')!='wavefront-temporal-history' or metadata.get('version')!=1
            or metadata.get('availability')!='dense_positive'
            or (metadata.get('width'),metadata.get('height'))!=(width,height)):
        raise ValueError('Invalid HDR history metadata')
    if metadata['history_sha256']!=sha256(path): raise ValueError('History payload changed')
    data=path.read_bytes()
    if len(data)!=16+3*width*height*4 or struct.unpack('<8sII',data[:16])!=(b'PTHIST1\0',width,height):
        raise ValueError('Invalid HDR history')
    rgb=np.frombuffer(data,dtype='<f4',offset=16).reshape(1,3,height,width).copy()
    if not np.isfinite(rgb).all() or (rgb<0).any(): raise ValueError('Invalid HDR history values')
    return rgb,metadata


def read_checkpoint_counts(path,width,height):
    path=Path(path)
    if not checkpoint_complete(path): raise ValueError('Incomplete renderer checkpoint')
    with path.open('rb') as stream:
        header=struct.unpack('<8sIIQ6I5Q',stream.read(88))
        if header[4:6]!=(width,height): raise ValueError('Checkpoint resolution mismatch')
        stream.seek(88+width*height*12)
        return np.frombuffer(stream.read(width*height*4),dtype='<u4').reshape(height,width).copy()


def immutable_json(path,value):
    if path.exists():
        if json.loads(path.read_text())!=value: raise ValueError(f'Frozen sequence inputs changed: {path}')
    else: write_json(path,value)


def history_hashes(path):
    return None if path is None else {'payload':sha256(path),'metadata':sha256(Path(str(path)+'.json'))}


def validate_still_cameras(frames):
    if len(frames)<2 or any(camera!=frames[0] for camera in frames[1:]):
        raise ValueError('Progressive still requires at least two passes with an identical camera')


def still_sampler_input(previous_frame,previous_history):
    """Static guides + encoded latest reconstruction, with identity correspondence.

    The trained sampler uses guides/motion/encoded history, not current RGB.
    This is valid only for a fixed camera and static scene, checked by the runner
    and the native history rendering contract. No current-pass rays are needed.
    """
    if (previous_frame.ndim!=4 or previous_frame.shape[:2]!=(1,16) or
            previous_history.shape!=(1,3,*previous_frame.shape[2:]) or
            not np.isfinite(previous_frame).all() or not np.isfinite(previous_history).all() or
            (previous_history<0).any()):
        raise ValueError('Invalid fixed-camera sampler history/guides')
    packed=previous_frame.copy()
    packed[:,:3]=previous_history
    packed[:,10:12]=0
    packed[:,12:15]=np.log1p(np.clip(previous_history,0,65535)).astype(np.float32)**np.float32(1/2.2)
    packed[:,15:16]=1
    return packed


def render_sequence(args):
    import tensorrt as trt
    from .tensorrt_export import infer
    from PIL import Image,ImageDraw,ImageFont
    renderer=args.renderer.resolve();cwd=args.renderer_cwd.resolve()
    denoiser=args.denoiser_engine.resolve();sampler=args.sampler_engine.resolve()
    d_report=engine_report(denoiser,'dense-temporal-v1')
    s_report=engine_report(sampler,'temporal-sampler-v1')
    if d_report['checkpoint_sha256']!=s_report['checkpoint_sha256'] or d_report['input']['shape']!=s_report['input']['shape']:
        raise ValueError('Temporal networks must share checkpoint and resolution')
    _,_,height,width=d_report['input']['shape']
    source=args.sequence.resolve();sequence=json.loads(source.read_text())
    frames=sequence['frames']
    progressive_still=getattr(args,'progressive_still',False)
    if progressive_still: validate_still_cameras(frames)
    if not frames or sequence['width']!=width or sequence['height']!=height:
        raise ValueError('Sequence/engine resolution mismatch')
    if args.workers<1 or not 1<=args.tile_size<=4096: raise ValueError('Invalid workers/work-tile size')
    if args.preview is not None:
        preview_report=json.loads((args.preview.parent/'presentation.json').read_text())
        if preview_report['checkpoint_sha256']!=d_report['checkpoint_sha256']:
            raise ValueError('Supplied previews use a different checkpoint')
    if not 1<args.average_spp<=args.max_spp<=63: raise ValueError('Require 1 < average <= max <= 63')
    if sequence.get('sample_start',0)<0 or sequence.get('sample_stride',8192)<args.max_spp:
        raise ValueError('Require nonnegative sample start and disjoint per-frame sample intervals')
    scene_path=Path(sequence['scene_file'])
    if not scene_path.is_absolute(): scene_path=source.parent/scene_path
    scene_path=scene_path.resolve();scene_base=json.loads(scene_path.read_text())
    for key in ('object','environment'):
        if key in scene_base and 'file' in scene_base[key]:
            value=Path(scene_base[key]['file'])
            if not value.is_absolute(): value=scene_path.parent/value
            scene_base[key]['file']=str(value.resolve())
    root=args.output.resolve()
    configuration={'format':'wavefront-temporal-sequence','version':1,'renderer_sha256':sha256(renderer),
        'denoiser_sha256':sha256(denoiser),'sampler_sha256':sha256(sampler),'sequence_sha256':sha256(source),
        'scene_manifest_sha256':sha256(scene_path),'average_spp':args.average_spp,'max_spp':args.max_spp,
        'sampling_mode':args.sampling_mode,'tile_size':args.tile_size,'workers':args.workers,
        'renderer_cwd':str(cwd),'frame_count':len(frames)}
    if progressive_still: configuration['mode']='progressive-still-history-v1'
    if root.exists() and not args.resume: raise FileExistsError('Use a new output or --resume')
    root.mkdir(parents=True,exist_ok=True);immutable_json(root/'run.json',configuration)
    logger=trt.Logger(trt.Logger.WARNING);runtime=trt.Runtime(logger)
    s_engine=runtime.deserialize_cuda_engine(sampler.read_bytes())
    d_engine=runtime.deserialize_cuda_engine(denoiser.read_bytes())
    if s_engine is None or d_engine is None: raise RuntimeError('Cannot load temporal TensorRT engines')
    adaptive_history=uniform_history=None
    reports=[]
    cumulative_counts=np.zeros((height,width),dtype=np.uint64)
    for index,camera in enumerate(frames):
        directory=root/f'frame_{index:06d}';directory.mkdir(exist_ok=True)
        scene=dict(scene_base,camera=camera)
        immutable_json(directory/'scene.json',scene)
        inputs={'frame_index':index,'adaptive_history':history_hashes(adaptive_history),
            'uniform_history':history_hashes(uniform_history),'camera':camera}
        previous_packed=root/f'frame_{index-1:06d}/adaptive/sampler-input.bin'
        if progressive_still and index:
            inputs['static_guides_sha256']=sha256(previous_packed)
        immutable_json(directory/'inputs.json',inputs)
        offset=sequence.get('sample_start',0)+index*sequence.get('sample_stride',8192)
        if offset+args.max_spp>2**32-1: raise ValueError('Sequence sample offset overflow')
        common=['--scene-file',str(directory/'scene.json'),'--width',str(width),'--height',str(height),
                '--tile-width',str(args.tile_size),'--tile-height',str(args.tile_size),'--samples-per-task','16',
                '--max-depth',str(sequence.get('max_depth',12)),
                '--rr-start-depth',str(sequence.get('russian_roulette_start_depth',5)),
                '--clamp-indirect',str(sequence.get('indirect_radiance_clamp',10)),
                '--rng',sequence.get('rng','pcg32'),'--sample-offset',str(offset),'--no-caustics']
        def phase(name,spp,previous=None,*,plan=None,pilot=False,initialize=False):
            out=directory/name
            extra=[]
            if previous is not None: extra+=['--history-input',str(previous)]
            if initialize: extra+=['--initialize-history']
            artifacts=[]
            if not pilot:
                extra+=['--history-output',str(out/'history.bin')]
                artifacts=['history.bin','history.bin.json']
            run_phase(renderer,common,directory,name,spp,denoiser,args.workers,plan=plan,
                sampler_input=True,cwd=cwd,coordinator_extra=extra,extra_artifacts=artifacts)
        print(f'Temporal frame {index+1}/{len(frames)}: sample offset {offset}',flush=True)
        if index==0:
            if progressive_still:
                phase('adaptive',args.average_spp,initialize=True)
            else:
                phase('uniform',args.average_spp,initialize=True)
                target=directory/'adaptive'
                if not target.exists(): shutil.copytree(directory/'uniform',target)
                else: phase('adaptive',args.average_spp,initialize=True)
            counts=np.full((height,width),args.average_spp,dtype=np.uint32)
        else:
            if not progressive_still: phase('pilot',1,adaptive_history,pilot=True)
            plan_path=directory/'allocation.json'
            if plan_path.exists():
                if sha256(plan_path)!=(directory/'allocation.sha256').read_text().strip():
                    raise ValueError('Frozen temporal plan changed')
                plan=json.loads(plan_path.read_text())
                if progressive_still and plan['static_guides_sha256']!=inputs['static_guides_sha256']:
                    raise ValueError('Static guides differ from frozen allocation inputs')
            else:
                if progressive_still:
                    history,_=read_history(adaptive_history,width,height)
                    packed=still_sampler_input(read_temporal_frame(previous_packed,width,height),history)
                else:
                    packed=read_temporal_frame(directory/'pilot/sampler-input.bin',width,height)
                logits=infer(s_engine,packed,input_name='frame_temporal_v1',output_name='sample_logits_v1')[0,0]
                np.save(directory/'sampler-logits.npy',logits)
                allocation=allocate_sampling_plan(logits,mode=args.sampling_mode,tile_width=args.tile_size,
                    # Reserve one sample per pixel for the dense-positive ABI;
                    # history-only passes trace that sample as part of the pass.
                    tile_height=args.tile_size,pilot_spp=1,average_spp=args.average_spp,max_spp=args.max_spp)
                plan={'format':'wavefront-adaptive-still-plan','version':2,'inference_mode':'temporal',
                    'policy':f'{"history" if progressive_still else "pilot"}_{args.sampling_mode}_softmax_v1','sampling_mode':args.sampling_mode,
                    'width':width,'height':height,'tile_width':args.tile_size,'tile_height':args.tile_size,
                    'pilot_spp':0 if progressive_still else 1,'average_spp':args.average_spp,'max_spp':args.max_spp,
                    'sampler_sha256':sha256(sampler),'denoiser_sha256':sha256(denoiser),
                    'history_sha256':sha256(adaptive_history),
                    'history_metadata_sha256':sha256(Path(str(adaptive_history)+'.json')),
                    **allocation.write_counts(directory/'allocation.counts.bin')}
                if progressive_still:
                    plan['static_guides_sha256']=inputs['static_guides_sha256']
                else:
                    plan.update(pilot_checkpoint='pilot/render.checkpoint',pilot_sha256=sha256(directory/'pilot/render.checkpoint'))
                write_json(plan_path,plan);(directory/'allocation.sha256').write_text(sha256(plan_path)+'\n')
            counts=read_count_map(plan,plan_path)
            phase('adaptive',args.max_spp,adaptive_history,plan=plan_path)
            if not progressive_still: phase('uniform',args.average_spp,uniform_history)
        adaptive_history=directory/'adaptive/history.bin'
        if not progressive_still: uniform_history=directory/'uniform/history.bin'
        np.save(directory/'sample-counts.npy',counts)
        from .inference_preview import allocation_images
        allocation_images(counts,args.max_spp)['allocation-heatmap'].save(directory/'allocation-map.png')
        row={'frame_index':index,'sample_offset':offset,'adaptive_paths':int(counts.sum()),
             'actual_average_spp':float(counts.mean()),'min_spp':int(counts.min()),'max_spp':int(counts.max())}
        cumulative_counts+=counts
        if progressive_still:
            row.update(role='final-render' if index==len(frames)-1 else 'history-preparation',
                       cumulative_average_spp=float(cumulative_counts.mean()),
                       cumulative_min_spp=int(cumulative_counts.min()),cumulative_max_spp=int(cumulative_counts.max()))
        for variant in (['adaptive'] if progressive_still else ['uniform','adaptive']):
            out=directory/variant
            actual_counts=read_checkpoint_counts(out/'render.checkpoint',width,height)
            expected_counts=args.average_spp if variant=='uniform' else counts
            if not np.all(actual_counts==expected_counts):
                raise ValueError(f'{variant} checkpoint does not match its sample allocation')
            row[variant+'_checkpoint_counts_verified']=True
            rgb,metadata=read_history(out/'history.bin',width,height)
            if metadata['frame_index']!=index: raise ValueError('History frame ordering mismatch')
            packed=read_temporal_frame(out/'sampler-input.bin',width,height)
            if progressive_still:
                row[variant+'_warp_valid_fraction']=float(packed[:,15:16].mean())
                row[variant+'_history_sha256']=sha256(out/'history.bin')
                if index==len(frames)-1:
                    Image.fromarray(display_rgb(rgb[0].transpose(1,2,0))).save(root/'final.png')
                continue
            Image.fromarray(display_rgb(packed[0,:3].transpose(1,2,0))).save(out/'raw.png')
            Image.fromarray(display_rgb(rgb[0].transpose(1,2,0))).save(out/'temporal.png')
            # Same current HDR input, guides, weights, and TensorRT backend.
            # Reset motion/history exactly as the existing spatial fallback.
            reset=packed.copy();reset[:,10:]=0
            spatial=infer(d_engine,reset,input_name='frame_temporal_v1')
            Image.fromarray(display_rgb(spatial[0].transpose(1,2,0))).save(out/'spatial.png')
            if args.preview is not None:
                reference=args.preview/f'frame_{index:06d}'/('uniform-4spp.png' if variant=='uniform' else 'adaptive-input.png')
                if reference.exists():
                    actual=display_rgb(packed[0,:3].transpose(1,2,0)).astype(np.float64)/255
                    expected=np.asarray(Image.open(reference),dtype=np.float64)/255
                    row[variant+'_input_vs_presentation_rmse']=float(np.sqrt(np.mean((actual-expected)**2)))
            row[variant+'_warp_valid_fraction']=float(packed[:,15:16].mean())
            row[variant+'_history_sha256']=sha256(out/'history.bin')
        reports.append(row);write_json(directory/'report.json',row)
        print(f'Frame {index+1} saved: {row["actual_average_spp"]:.6f} average SPP, range {counts.min()}..{counts.max()}',flush=True)
    if progressive_still:
        np.save(root/'cumulative-sample-counts.npy',cumulative_counts)
        write_json(root/'sequence-report.json',{'configuration':configuration,'frames':reports,
            'scope':'Experimental fixed-camera progressive still. Uniform initialization, then history-only adaptive allocation and temporal reconstruction; no per-pass pilot or uniform controls.',
            'final':{'image':'final.png','image_sha256':sha256(root/'final.png'),
                'history':str(adaptive_history.relative_to(root)),**history_hashes(adaptive_history),
                'average_spp':float(cumulative_counts.mean()),'min_spp':int(cumulative_counts.min()),
                'max_spp':int(cumulative_counts.max()),'maximum_spp_scope':'per pass, not cumulative'},
            'display':'Reinhard/gamma, matching supplied previews. Linear HDR retained in final history bundle.'})
        print('Progressive still complete:',root/'final.png',flush=True)
        return
    try: font=ImageFont.truetype('DejaVuSans.ttf',26)
    except OSError: font=ImageFont.load_default()
    last=root/f'frame_{len(frames)-1:06d}'
    panels=[(last/'uniform/spatial.png','Uniform / history off'),(last/'uniform/temporal.png','Uniform / temporal history'),
            (last/'adaptive/spatial.png','Adaptive / history off / same current samples'),
            (last/'adaptive/temporal.png','Adaptive / temporal history')]
    def grid(path,crop=None):
        w,h=(width,height) if crop is None else (crop[2]-crop[0],crop[3]-crop[1])
        canvas=Image.new('RGB',(2*w,2*(h+48)),'#181818');draw=ImageDraw.Draw(canvas)
        for index,(source,title) in enumerate(panels):
            with Image.open(source) as im:
                if crop: im=im.crop(crop)
                x=index%2*w;y=index//2*(h+48)
                canvas.paste(im,(x,y+48));draw.text((x+12,y+12),title,font=font,fill='white')
        canvas.save(path)
    grid(root/'history-comparison.png')
    grid(root/'mirror-crop.png',(1024,128,min(width,1792),min(height,640)))
    animations=[]
    for index in range(len(frames)):
        directory=root/f'frame_{index:06d}'
        canvas=Image.new('RGB',(960,2*(270+32)),'#181818');draw=ImageDraw.Draw(canvas)
        for slot,(variant,kind) in enumerate([('uniform','spatial'),('uniform','temporal'),('adaptive','spatial'),('adaptive','temporal')]):
            with Image.open(directory/variant/(kind+'.png')) as im:
                image=im.resize((480,270),Image.Resampling.LANCZOS)
            x=slot%2*480;y=slot//2*302
            draw.text((x+8,y+8),f'Frame {index}: {variant} / {kind}',fill='white')
            canvas.paste(image,(x,y+32))
        animations.append(canvas)
    palette=animations[0].quantize(colors=256)
    animation=[im.quantize(palette=palette,dither=Image.Dither.NONE) for im in animations]
    animation[0].save(root/'history-comparison.gif',save_all=True,append_images=animation[1:],
                      duration=167,loop=0,optimize=False,disposal=2)
    write_json(root/'sequence-report.json',{'configuration':configuration,'frames':reports,
        'history':'Linear HDR with model/camera/sampling-contract checks; encode-before-warp and geometric visibility.',
        'display':'Same Reinhard/gamma display as supplied PyTorch previews.',
        'reference_scope':'Supplied presentation previews only; no PyTorch preview generation or training.',
        'input_comparison_scope':'Uniform uses the original four-sample interval. Adaptive native prefixes differ from the presentation independent-layer replay.',
        'scope':'Native tracing and coordinator denoising; TensorRT sampler/denoiser; independent adaptive and uniform histories.'})
    print('Temporal sequence complete:',root,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--renderer',type=Path,required=True)
    parser.add_argument('--renderer-cwd',type=Path,required=True)
    parser.add_argument('--denoiser-engine',type=Path,required=True)
    parser.add_argument('--sampler-engine',type=Path,required=True)
    parser.add_argument('--sequence',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--preview',type=Path)
    parser.add_argument('--average-spp',type=int,default=4)
    parser.add_argument('--max-spp',type=int,default=63)
    parser.add_argument('--sampling-mode',choices=['tile','pixel'],default='pixel')
    parser.add_argument('--tile-size',type=int,default=128)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--progressive-still',action='store_true',
        help='Experimental fixed-camera history-only allocation without per-pass pilots; publish final.png only')
    args=parser.parse_args()
    try: render_sequence(args)
    except (ValueError,OSError,RuntimeError) as error: parser.exit(1,f'Temporal sequence failed: {error}\n')


if __name__=='__main__': main()
