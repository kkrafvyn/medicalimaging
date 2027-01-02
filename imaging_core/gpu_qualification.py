"""Real CUDA numerical qualification for operator-supplied, pinned ONNX weights.

This is numerical validation, not clinical validation. CPU execution can never
produce a successful GPU receipt through this entrypoint.
"""
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime,timezone
import numpy as np


def compare_outputs(reference,candidate,*,atol=1e-4,rtol=1e-3,threshold=.65,min_dice=.99):
    if not all(math.isfinite(v) for v in (atol,rtol,threshold,min_dice)) or min(atol,rtol)<0 or not 0<threshold<1 or not 0<=min_dice<=1:
        raise ValueError('Invalid numerical qualification policy')
    a,b=np.asarray(reference,dtype=np.float32),np.asarray(candidate,dtype=np.float32)
    if a.shape!=b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Invalid numerical outputs')
    cutoff=math.log(threshold/(1-threshold))
    x,y=a>=cutoff,b>=cutoff
    total=int(x.sum()+y.sum())
    dice=2*int((x&y).sum())/total if total else 1.
    return dict(passed=bool(np.allclose(a,b,atol=atol,rtol=rtol) and dice>=min_dice),
                max_absolute_error=float(np.max(np.abs(a-b))),mask_dice=dice,
                atol=atol,rtol=rtol,threshold=threshold,min_dice=min_dice)


def validate_gpu_receipt(receipt,model_sha256,gpu_name):
    if (not isinstance(receipt,dict) or receipt.get('model_sha256')!=model_sha256
            or receipt.get('passed') is not True or receipt.get('cuda_nodes_executed',0)<1
            or receipt.get('engine')!='onnx' or receipt.get('provider')!='CUDAExecutionProvider'
            or receipt.get('cpu_nodes_executed')!=0 or receipt.get('samples',0)<1
            or receipt.get('gpu_name')!=gpu_name or receipt.get('clinical_use') is not False):
        raise ValueError('A matching real-GPU qualification receipt is required')
    return receipt


def qualify(model_path,input_paths,expected_sha256,*,threshold=.65):
    import torch
    import onnxruntime as ort
    from .backend_adapters import OnnxPredictor
    from .cloud_adaptive import load_npy
    model_path=Path(model_path)
    if model_path.stat().st_size>1024**3: raise ValueError('Qualification model too large')
    with model_path.open('rb') as stream: actual=hashlib.file_digest(stream,'sha256').hexdigest()
    if actual!=expected_sha256: raise ValueError('Model digest mismatch')
    if not torch.cuda.is_available() or 'CUDAExecutionProvider' not in ort.get_available_providers():
        raise RuntimeError('Real CUDA hardware and CUDAExecutionProvider are required; no GPU validation ran')
    inputs=[];digests=[]
    for path in input_paths:
        if Path(path).stat().st_size>64*1024*1024: raise ValueError('Qualification input too large')
        data=Path(path).read_bytes()
        if len(data)>64*1024*1024: raise ValueError('Qualification input too large')
        inputs.append(load_npy(data,16*1024*1024));digests.append(hashlib.sha256(data).hexdigest())
    if not inputs: raise ValueError('At least one real prepared input is required')
    reference=OnnxPredictor(model_path)
    with TemporaryDirectory(prefix='imaging-qualification-') as folder:
        options=ort.SessionOptions();options.enable_profiling=True
        options.profile_file_prefix=str(Path(folder)/'cuda-profile')
        options.add_session_config_entry('session.disable_cpu_ep_fallback','1')
        session=ort.InferenceSession(str(model_path),providers=['CUDAExecutionProvider'],sess_options=options)
        session.disable_fallback()
        if 'CUDAExecutionProvider' not in session.get_providers():
            raise RuntimeError('CUDA provider failed to initialize')
        candidate=OnnxPredictor(session=session)
        comparisons=[compare_outputs(reference(x).numpy(),candidate(x).numpy(),threshold=threshold) for x in inputs]
        profile=Path(session.end_profiling())
        events=json.loads(profile.read_text(encoding='utf-8'))
        providers=[e.get('args',{}).get('provider') for e in events if e.get('cat')=='Node']
        cuda_count=providers.count('CUDAExecutionProvider');cpu_count=providers.count('CPUExecutionProvider')
    receipt=dict(passed=all(c['passed'] for c in comparisons) and cuda_count>0 and cpu_count==0,
                 model_sha256=actual,input_sha256=digests,samples=len(inputs),engine='onnx',provider='CUDAExecutionProvider',
                 gpu_name=torch.cuda.get_device_name(0),cuda_nodes_executed=cuda_count,
                 cpu_nodes_executed=cpu_count,torch_version=torch.__version__,
                 cuda_version=torch.version.cuda,onnxruntime_version=ort.__version__,
                 completed_at=datetime.now(timezone.utc).isoformat(),comparisons=comparisons,
                 research_only=True,clinical_use=False)
    if not receipt['passed']: raise RuntimeError('GPU numerical or provider-execution qualification failed')
    return receipt


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',required=True,type=Path)
    parser.add_argument('--sha256',required=True)
    parser.add_argument('--input',required=True,action='append',type=Path)
    parser.add_argument('--threshold',type=float,default=.65)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    receipt=qualify(args.model,args.input,args.sha256,threshold=args.threshold)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__': main()
