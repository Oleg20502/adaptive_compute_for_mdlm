"""Question features from DUO's actual first ancestral forward at t=1."""
from contextlib import nullcontext
from pathlib import Path
import random

import numpy as np

from .data import generation_view
from .deterministic_analysis import atomic_npz
from .io import atomic_json, file_hash, fingerprint, read_json, seed_for


def first_forward(backend, prompts, seed):
    """Return features and a live first-forward cache (never persisted).

    No transition is taken: s depends on the budget that the router will choose.
    The caller can reuse xt/log_probs and current RNG state in routed decoding.
    """
    import torch
    from torch.nn import functional as F
    from samplers import AncestralContext
    if not prompts or any(set(q) != {'question','example_id'} for q in prompts):
        raise ValueError('First forward accepts nonempty gold-free prompts only')
    random.seed(seed); np.random.seed(seed % 2**32)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    b=backend; device=next(b.model.parameters()).device
    sep=b.tokenizer(b.settings['separator'],add_special_tokens=False).input_ids
    questions=[b.tokenizer(q['question'].strip(),add_special_tokens=False).input_ids for q in prompts]
    prefixes=[[b.tokenizer.bos_token_id]+q+sep for q in questions]
    if any(not q for q in questions) or any(len(p)>=b.settings['length'] for p in prefixes):
        raise ValueError('Empty question or prefix fills context')
    lengths=torch.tensor([len(p) for p in prefixes],device=device)
    padded=torch.zeros((len(prompts),max(map(len,prefixes))),dtype=torch.long,device=device)
    for i,p in enumerate(prefixes):padded[i,:len(p)]=torch.tensor(p,device=device)
    state=b.model.sampler.init_state(b.model,len(prompts),num_steps=8,
        prefix_tokens=padded,prefix_lengths=lengths)
    if float(state.timesteps[0]) != 1. or state.nfe != 0:
        raise RuntimeError('Expected first ancestral state t=1, nfe=0')
    initial=state.xt.clone(); captured=[]; calls=[0]
    def capture(module,args):
        hidden=args[0]
        captured.append(torch.stack([hidden[i,1:1+len(q)].float().mean(0) for i,q in enumerate(questions)]))
    def count(*args):calls[0]+=1
    hook=b.model.backbone.output_layer.linear.register_forward_pre_hook(capture)
    counter=b.model.backbone.register_forward_pre_hook(count)
    precision=torch.autocast('cuda',dtype=torch.bfloat16) if b.settings['precision']=='bf16' else nullcontext()
    sdpa=nullcontext()
    if b.sdpa_backend != 'auto':
        from torch.nn.attention import SDPBackend, sdpa_kernel
        kernels=[SDPBackend.MATH]
        if b.sdpa_backend=='flash_math':kernels.insert(0,SDPBackend.FLASH_ATTENTION)
        sdpa=sdpa_kernel(kernels)
    try:
        with torch.inference_mode(),precision,sdpa:
            _,alpha=b.model.noise(state.ones*state.timesteps[0])
            sigma=b.model._sigma_from_alphat(alpha)
            log_probs=b.model.forward(xt=state.xt,sigma=sigma,
                context=AncestralContext(temperature=b.settings['temperature']))
            if calls[0]!=1 or len(captured)!=1 or not torch.equal(state.xt,initial):
                raise RuntimeError('First feature forward changed state or used multiple calls')
            features=F.normalize(captured[0],p=2,dim=1).cpu().numpy()
    finally:
        hook.remove();counter.remove()
    cache=dict(state=state,log_probs=log_probs,sigma=sigma,
               rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state() if device.type=='cuda' else None,
               forwards=1,t=1.)
    return features,cache


def feature_jobs(snapshot, s):
    jobs=[]
    for split in ['train','calibration','dev']:
        rows=generation_view(snapshot['parts'][split])
        for draw in range(s['feature_draws']):
            for at in range(0,len(rows),s['feature_batch_size']):
                job=dict(split=split,draw=draw,start=at,prompts=rows[at:at+s['feature_batch_size']])
                job['job_id']=fingerprint(job)
                job['seed']=seed_for(s['feature_seed'],job['job_id'])
                jobs.append(job)
    return jobs


def read_shard(output,job,identity):
    path=Path(output)/'feature_shards'/f"{job['job_id']}.npz"
    desc=path.with_suffix('.json')
    if not desc.exists():return None
    meta=read_json(desc)
    if meta['identity']!=identity or meta['job']!=job or meta['sha256']!=file_hash(path):
        raise ValueError('Feature shard identity/hash differs')
    with np.load(path,allow_pickle=False) as z:
        x=z['features'].copy()
        if z['ids'].tolist()!=[q['example_id'] for q in job['prompts']]:raise ValueError('Feature IDs differ')
    if x.ndim!=2 or len(x)!=len(job['prompts']) or not np.isfinite(x).all():
        raise ValueError('Invalid feature shard')
    return x


def worker(request):
    output=Path(request['output']);identity=request['identity']
    pending=[j for j in request['jobs'] if read_shard(output,j,identity) is None]
    if not pending:return
    cfg=request['cfg'];mock=cfg['backend']['kind']=='mock'
    if not mock:
        from .backends import SFLMBackend
        backend=SFLMBackend(cfg['backend'],cfg['generation'])
        atomic_json(output/'feature_workers'/f"rank{request['rank']}"/'backend.json',backend.metadata)
        if backend.metadata!=read_json(request['source_backend']):
            raise ValueError('DUO feature backend differs from collected labels')
    for job in pending:
        if mock:
            rng=np.random.default_rng(job['seed'])
            x=rng.normal(size=(len(job['prompts']),16)).astype(np.float32)
            x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
        else:
            x,cache=first_forward(backend,job['prompts'],job['seed'])
            del cache
        path=output/'feature_shards'/f"{job['job_id']}.npz"
        atomic_npz(path,ids=np.asarray([q['example_id'] for q in job['prompts']]),features=x)
        atomic_json(path.with_suffix('.json'),dict(identity=identity,job=job,sha256=file_hash(path),
            recipe='ancestral uniform prior; prefix clamped; t=1; question-only-final-hidden-l2',
            feature_forward_nfe=1,incremental_decode_nfe=0))
        print(f"feature {job['split']} draw={job['draw']} start={job['start']}",flush=True)


def assemble(output,snapshot,s,identity,jobs):
    output=Path(output);result={}
    for split in ['train','calibration','dev']:
        rows=snapshot['parts'][split];values=None;filled=np.zeros((len(rows),s['feature_draws']),bool)
        for j in [j for j in jobs if j['split']==split]:
            x=read_shard(output,j,identity)
            if x is None:raise ValueError('Missing feature shard')
            if values is None:values=np.empty((len(rows),s['feature_draws'],x.shape[1]),np.float32)
            if x.shape[1]!=values.shape[2]:raise ValueError('Feature dimension changed')
            at=j['start'];end=at+len(x)
            if filled[at:end,j['draw']].any():raise ValueError('Duplicate feature cells')
            values[at:end,j['draw']]=x;filled[at:end,j['draw']]=True
        if not filled.all():raise ValueError('Incomplete features')
        result[split]=values;result[split+'_ids']=np.asarray([q['example_id'] for q in rows])
    atomic_npz(output/'features.npz',**result)
    atomic_json(output/'features_ready.json',dict(identity=identity,sha256=file_hash(output/'features.npz'),
        draws=s['feature_draws'],t=1.,recipe='first-forward-uniform-prior-question-hidden-l2',
        incremental_decode_nfe=0,feature_forward_nfe=1))
