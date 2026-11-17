"""Cached first-forward DUO decoding using the unmodified upstream steps."""
from contextlib import nullcontext
from copy import copy
from pathlib import Path
import time

import numpy as np

from .collection import shard_rows
from .duo_router_features import first_forward
from .io import atomic_json, atomic_jsonl, file_hash, read_json, seed_for


class CachedModel:
    def __init__(self,model,log_probs,xt,sigma):
        self.model=model;self.log_probs=log_probs;self.xt=xt;self.sigma=sigma;self.used=False

    def __getattr__(self,name):return getattr(self.model,name)

    def forward(self,xt,sigma,**kwargs):
        import torch
        if not self.used:
            if not torch.equal(xt,self.xt) or not torch.equal(sigma,self.sigma):
                raise RuntimeError('Cached first forward has a different state/time')
            self.used=True;value=self.log_probs;self.log_probs=None
            return value
        return self.model.forward(xt=xt,sigma=sigma,**kwargs)


def continue_group(backend,cache,indices,k,transition_seed,reuse=True):
    """Finish a subgroup, with exactly K-1 physical forwards if reuse=True."""
    import torch
    state=copy(cache['state']);device=state.xt.device
    ix=torch.as_tensor(indices,dtype=torch.long,device=device)
    for name in ['xt','ones','prefix_tokens','prefix_lengths']:
        value=getattr(state,name)
        setattr(state,name,value.index_select(0,ix).clone() if value is not None else None)
    state.timesteps=torch.linspace(1,1e-5,k+1,device=device)
    state.start_idx=int(state.prefix_lengths.min());state.step_idx=0;state.nfe=0;state.done=False
    initial=state.xt.clone();calls=[0]
    def count(*args):calls[0]+=1
    hook=backend.model.backbone.register_forward_pre_hook(count)
    proxy=(CachedModel(backend.model,cache['log_probs'].index_select(0,ix),initial,
                       cache['sigma'].index_select(0,ix)) if reuse else backend.model)
    torch.manual_seed(transition_seed)
    if device.type=='cuda':torch.cuda.manual_seed_all(transition_seed)
    precision=torch.autocast('cuda',dtype=torch.bfloat16) if backend.settings['precision']=='bf16' else nullcontext()
    sdpa=nullcontext()
    if backend.sdpa_backend!='auto':
        from torch.nn.attention import SDPBackend,sdpa_kernel
        kernels=[SDPBackend.MATH]
        if backend.sdpa_backend=='flash_math':kernels.insert(0,SDPBackend.FLASH_ATTENTION)
        sdpa=sdpa_kernel(kernels)
    try:
        with torch.inference_mode(),precision,sdpa:
            while not state.done:
                state=backend.model.sampler.step(proxy,state)
                for row,length in enumerate(state.prefix_lengths):
                    if not torch.equal(state.xt[row,:length],state.prefix_tokens[row,:length]):
                        raise RuntimeError('DUO prefix changed during continuation')
        if calls[0] != k-int(reuse) or state.nfe!=k or (reuse and not proxy.used):
            raise RuntimeError('Cached continuation NFE mismatch')
    finally:hook.remove()
    return state.xt,calls[0]


class Head:
    def __init__(self,bundle,device):
        from .router.models import make_head
        self.bundle=bundle;self.device=device;self.model=None
        for name in ['weights','normalization']:
            if file_hash(bundle[name])!=bundle[name+'_sha256']:raise ValueError('Frozen head artifact changed')
        with np.load(bundle['normalization'],allow_pickle=False) as z:self.mean=z['mean'].copy();self.scale=z['scale'].copy()
        with np.load(bundle['weights'],allow_pickle=False) as z:self.weights={k:z[k].copy() for k in z.files}
        v=bundle['variant']
        if v['head']!='ridge':
            import torch
            outputs=len(bundle['costs'])-int(v['loss'].startswith('direct_'))
            self.model=make_head(len(self.mean),outputs,v['head'],v).to(device).eval()
            self.model.load_state_dict({k:torch.as_tensor(x) for k,x in self.weights.items()})

    def predict(self,x):
        from .stochastic_router_heads import scores,relative
        x=np.asarray((x-self.mean)/self.scale,np.float32)
        if self.model is None:return relative(x@self.weights['coef']+self.weights['intercept'])
        import torch
        from .router.features import full_precision
        with torch.inference_mode(),full_precision():
            return scores(self.model(torch.as_tensor(x,device=self.device)),self.bundle['variant']).cpu().numpy()


def decode(backend,head,prompts,job):
    from .router.policy import probabilities
    import torch
    if torch.cuda.is_available():torch.cuda.synchronize()
    started=time.perf_counter()
    features,cache=first_forward(backend,prompts,job['seed'])
    if job['pool']=='routed':
        q=probabilities(head.bundle['policies'][str(job['K'])],head.predict(features),np.asarray(head.bundle['costs']))
        rng=np.random.default_rng(seed_for(job['seed'],'routing-price-coin',job['stream']))
        actions=np.minimum((rng.random(len(prompts))[:,None]>q.cumsum(1)).sum(1),q.shape[1]-1)
        selected=np.asarray(head.bundle['costs'],int)[actions]
    else:selected=np.asarray(job['assigned_k'],int)
    output=[None]*len(prompts);weighted_calls=len(prompts)
    for k in sorted(set(selected)):
        ix=np.flatnonzero(selected==k)
        tokens,calls=continue_group(backend,cache,ix,int(k),seed_for(job['seed'],'transition',int(k)))
        weighted_calls+=len(ix)*calls
        for local,i in enumerate(ix):
            length=int(cache['state'].prefix_lengths[i]);prefix=cache['state'].prefix_tokens[i,:length].cpu().tolist()
            suffix=tokens[local,length:].cpu().tolist()
            mask=getattr(backend.model,'mask_index',getattr(backend.tokenizer,'mask_token_id',None))
            output[i]=dict(output=backend.tokenizer.decode(suffix,skip_special_tokens=True),prompt_token_ids=prefix,
                generated_token_ids=suffix,prompt_length=length,generation_length=len(suffix),actual_nfe=int(k),
                selected_k=int(k),prefix_preserved=True,contains_mask=mask in suffix if mask is not None else None,
                first_forward_reused=True)
    if weighted_calls!=int(selected.sum()):raise RuntimeError('Weighted physical NFE differs from selected budgets')
    if torch.cuda.is_available():torch.cuda.synchronize()
    return output,dict(batch_seconds=time.perf_counter()-started,weighted_backbone_nfe=weighted_calls,
        timing_note='Diagnostic only: independent also computes discarded feature pooling; not a latency benchmark.')


def smoke(backend,prompts,output):
    """GPU smoke executes only when the user starts the worker."""
    import torch
    x,cache=first_forward(backend,prompts[:2],11201)
    rows=[]
    for k in [8,16,32,64]:
        ix=np.arange(len(x));seed=seed_for(11201,'smoke',k)
        a,cached_calls=continue_group(backend,cache,ix,k,seed,True)
        b,uncached_calls=continue_group(backend,cache,ix,k,seed,False)
        if not torch.equal(a,b):raise RuntimeError('Cached and upstream uncached continuation differ')
        rows.append(dict(K=k,cached_forwards=cached_calls+1,uncached_forwards=uncached_calls,identical_tokens=True))
    atomic_json(output,dict(complete=True,measurements=rows,
        note='Same uniform initial state and continuation RNG; first forward reused, upstream steps unchanged.'))


def worker(request):
    output=Path(request['output']);jobs=request['jobs'];identity=request['experiment_id']
    pending=[j for j in jobs if shard_rows(output,j,identity) is None]
    if not pending:return
    cfg=request['cfg'];mock=cfg['backend']['kind']=='mock';heads={}
    if not mock:
        from .backends import SFLMBackend
        backend=SFLMBackend(cfg['backend'],cfg['generation'])
        atomic_json(Path(request['rank_output'])/'backend.json',backend.metadata)
        if backend.metadata!=read_json(request['source_backend']):raise ValueError('Routed backend differs from source labels')
        smoke(backend,pending[0]['prompts'],Path(request['rank_output'])/'smoke.json')
    for job in pending:
        if mock:
            rng=np.random.default_rng(job['seed'])
            ks=(rng.choice(request['bundles'][job['grid']]['costs'],len(job['prompts'])) if job['pool']=='routed' else job['assigned_k'])
            generated=[dict(output=('def solution():\n    return 0' if rng.random()<.5 else ''),actual_nfe=int(k),
                selected_k=int(k),prefix_preserved=True,first_forward_reused=True,contains_mask=False) for k in ks]
            timing=dict(batch_seconds=.001,weighted_backbone_nfe=int(np.sum(ks)))
        else:
            if job['grid'] not in heads:heads[job['grid']]=Head(request['bundles'][job['grid']],'cuda')
            generated,timing=decode(backend,heads[job['grid']],job['prompts'],job)
        rows=[dict(**sample,**timing,example_id=q['example_id'],job_id=job['job_id'],experiment_id=identity,
            K=job['K'],pool=job['pool'],rollout_id=job['rollout_id'],seed=job['seed'],backend=cfg['backend']['kind'],
            stream=job['stream'],grid=job['grid'],batch_size=len(job['prompts'])) for q,sample in zip(job['prompts'],generated)]
        atomic_jsonl(output/'samples'/f"{job['job_id']}.jsonl",rows)
        shard_rows(output,job,identity)
        print(f"{job['pool']} {job['stream']} rollout={job['rollout_id']} n={len(rows)}",flush=True)
