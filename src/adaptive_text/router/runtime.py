"""Frozen prompt-only policies: actual routed generation and latency measurement."""
from pathlib import Path
import time

import numpy as np

from ..allocation import optimize
from ..io import atomic_json, atomic_jsonl, file_hash, fingerprint, read_json, read_jsonl, seed_for
from .features import Encoder, text_matrix, full_precision
from .models import load_run, make_head, predict
from .policy import probabilities
from . import features as feature_module, policy as policy_module


class Runtime:
    def __init__(self,bundle,backend=None):
        self.bundle=bundle;self.cfg=bundle['cfg']
        path=Path(bundle['model_directory'])
        if file_hash(path/'model.json')!=bundle['model_sha256']:
            raise ValueError('Frozen policy checkpoint differs')
        self.desc,self.weights=load_run(path)
        if self.desc['feature_code_sha256']!=file_hash(feature_module.__file__) or bundle['policy_code_sha256']!=file_hash(policy_module.__file__):
            raise ValueError('Frozen feature/policy implementation differs; recreate the study with this code')
        if self.desc['weights_sha256']!=bundle['weights_sha256']:
            raise ValueError('Frozen policy weights differ')
        self.encoder=(Encoder(self.cfg,self.desc['encoder'],backend) if self.desc['encoder'] not in {'numeric','tfidf'} else None)
        self.model=None
        if self.desc['kind']=='neural':
            import torch
            state={k:torch.as_tensor(v.copy()) for k,v in self.weights.items()}
            d=(state['weight'].shape[1] if self.desc['head']=='linear' else state['1.weight'].shape[1])
            self.model=make_head(d,self.desc['outputs'],self.desc['head'],self.desc['network'])
            self.model.load_state_dict(state)
            self.model.to(self.cfg['router']['device']).eval()

    def values(self,prompts):
        if any(set(p)!={'question','example_id'} for p in prompts):raise ValueError('Runtime accepts only questions and IDs')
        if self.encoder:
            size=self.cfg['router']['feature_batch_size']
            x=np.concatenate([self.encoder.encode(prompts[at:at+size]) for at in range(0,len(prompts),size)])
        else:
            x,_=text_matrix(self.desc['encoder'],[p['question'] for p in prompts],self.desc['preprocessing'],self.cfg)
        if self.model is None:return predict(self.weights,self.desc,x)
        import torch
        with torch.inference_mode(),full_precision():
            return torch.sigmoid(self.model(torch.as_tensor(x,dtype=torch.float32,device=self.cfg['router']['device']))).cpu().numpy()

    def policy(self,budget):
        return next((v for k,v in self.bundle['policies']['policies'].items() if float(k)==float(budget)),None)


def synchronize(cfg):
    if cfg['backend']['kind']=='sflm':
        import torch
        torch.cuda.synchronize()


def execute(runtime,backend,prompts,budget,seed,independent=None,assignment=None):
    cfg=runtime.cfg;costs=np.asarray(cfg['generation']['budgets'],float)
    rng=np.random.default_rng(seed)
    synchronize(cfg);start=time.perf_counter()
    if independent is None:
        p=runtime.values(prompts)
        synchronize(cfg);feature_done=time.perf_counter()
        policy=runtime.policy(budget)
        if policy is None:raise ValueError('Requested budget is not present/feasible in the frozen policy')
        q=probabilities(policy,p,costs)
        actions=(rng.random(len(prompts))[:,None]>q.cumsum(1)).sum(1) if assignment is None else assignment
        if np.any(q[np.arange(len(prompts)),actions]<=0):
            raise ValueError('Runtime assignment differs from the frozen policy support')
        overhead=runtime.desc['extra_dlm_nfe']
    else:
        feature_done=time.perf_counter();overhead=0
        # Stratified counts reduce independent sampling fluctuations in a latency
        # comparison. Assignment is shuffled independently of question content.
        expected=np.asarray(independent)*len(prompts)
        counts=np.floor(expected).astype(int)
        order=np.argsort(-(expected-counts),kind='stable')
        counts[order[:len(prompts)-counts.sum()]]+=1
        actions=np.repeat(np.arange(len(costs)),counts)
        rng.shuffle(actions)
    routed=time.perf_counter()
    rows=[None]*len(prompts)
    batch=cfg['generation']['batch_size']
    for j,k in enumerate(costs.astype(int)):
        indices=np.flatnonzero(actions==j)
        for at in range(0,len(indices),batch):
            ix=indices[at:at+batch]
            samples,_=backend.generate([prompts[i] for i in ix],int(k),seed_for(seed,'generation',int(k),at))
            for i,sample in zip(ix,samples):
                rows[i]={**sample,**prompts[i],'K':int(k),'extra_dlm_nfe':overhead,
                         'seed':seed_for(seed,'generation',int(k),at)}
    synchronize(cfg);end=time.perf_counter()
    metric={'questions':len(prompts),'budget_cap':budget,'mean_nfe':float(costs[actions].mean()+overhead),
            'generation_mean_nfe':float(costs[actions].mean()),'feature_seconds':feature_done-start,
            'routing_seconds':routed-feature_done,'generation_seconds':end-routed,
            'total_seconds':end-start,'samples_per_second':len(prompts)/(end-start),
            'allocation':np.bincount(actions,minlength=len(costs)).astype(float).tolist()}
    metric['allocation']=[x/len(prompts) for x in metric['allocation']]
    return rows,metric


def benchmark_worker(request):
    output=Path(request['output']);bundle=read_json(output/'selected_policy.json');cfg=bundle['cfg'];r=cfg['router']
    rows=read_json(output/'questions.json')['dev'][:r['benchmark_questions']]
    prompts=[{'example_id':x['example_id'],'question':x['question']} for x in rows]
    identity=fingerprint({'bundle':bundle,'prompts':prompts,'code':file_hash(__file__),
        'repeats':r['benchmark_repeats'],'warmup':r['benchmark_warmup']})
    target=output/'runtime'/identity[:24];target.mkdir(parents=True,exist_ok=True)
    if (target/'benchmark.json').exists():
        saved=read_json(target/'benchmark.json')
        if saved['identity']!=identity:
            raise ValueError('Completed benchmark settings changed; use a new study output')
        for item in saved['measurements']:
            slug=f"{item['budget_cap']}_{item['repeat']}_{item['kind']}"
            if (read_json(target/(slug+'.json'))!=item or
                    file_hash(target/(slug+'.jsonl'))!=item['samples_sha256']):
                raise ValueError('Corrupt completed runtime benchmark')
        atomic_json(output/'benchmark.json',saved)
        return saved  # Do not load the model or repeat warmup on resume.
    with np.load(output/'dev.npz',allow_pickle=False) as f:est=f['est'].mean(2);costs=f['costs']
    from ..backends import make_backend
    started=time.perf_counter();backend=make_backend(cfg['backend'],cfg['generation'])
    runtime=Runtime(bundle,backend)
    loaded=time.perf_counter()-started
    for repeat in range(r['benchmark_warmup']):
        runtime.values(prompts[:cfg['generation']['batch_size']])
        for k in cfg['generation']['budgets']:
            backend.generate(prompts[:cfg['generation']['batch_size']],k,seed_for(r['runtime_seed'],'warmup',repeat,k))
    measurements=[]
    for b in r['primary_budgets']:
        for repeat in range(r['benchmark_repeats']):
            # Alternate the order between repeats to expose timing drift.
            # The independent mixture uses the router's expected cost on this
            # prompt batch, computed without any correctness labels.
            p=runtime.values(prompts)
            policy=runtime.policy(b)
            q=probabilities(policy,p,costs)
            seed=seed_for(r['runtime_seed'],'benchmark',b,repeat,'router')
            assigned=(np.random.default_rng(seed).random(len(prompts))[:,None]>q.cumsum(1)).sum(1)
            matched=float(costs[assigned].mean())+runtime.desc['extra_dlm_nfe']
            iq=optimize(est,costs,matched,'independent')[0]
            for kind in (['router','independent'] if repeat%2==0 else ['independent','router']):
                slug=f'{b}_{repeat}_{kind}';marker=target/(slug+'.json');samples_path=target/(slug+'.jsonl')
                if marker.exists():
                    record=read_json(marker)
                    if record['identity']!=identity or record['samples_sha256']!=file_hash(samples_path):
                        raise ValueError('Runtime benchmark inputs/results changed; use a new study output')
                else:
                    samples,metric=execute(runtime,backend,prompts,b,
                        seed_for(r['runtime_seed'],'benchmark',b,repeat,kind),iq if kind=='independent' else None,
                        assigned if kind=='router' else None)
                    atomic_jsonl(samples_path,samples)
                    record={'identity':identity,'kind':kind,'repeat':repeat,**metric,
                            'samples_sha256':file_hash(samples_path)}
                    atomic_json(marker,record)
                measurements.append(record)
    summary={'identity':identity,'mock':cfg['backend']['kind']=='mock','model_loading_seconds':loaded,
        'artifacts':str(target.resolve()),
        'measurements':measurements,'note':'Actual prompt encoding, routing, K bucketing and generation; '
        'disk writes/scoring/model loading excluded. Backend generate includes tokenization/decoding. '
        'Independent assignments are stratified/shuffled to match actual router NFE up to count rounding; '
        'planning predictions are outside timing, every timed router run recomputes its features.'}
    summary['budgets']=[]
    for b in r['primary_budgets']:
        times={kind:float(np.mean([m['total_seconds'] for m in measurements if m['kind']==kind and m['budget_cap']==b]))
               for kind in ['router','independent']}
        summary['budgets'].append({'budget':b,**times,'latency_speedup':times['independent']/times['router']})
    atomic_json(target/'benchmark.json',summary)
    atomic_json(output/'benchmark.json',summary)
    return summary


def sample_worker(request):
    output=Path(request['output']);bundle=read_json(request['policy']);cfg=bundle['cfg']
    inputs=read_jsonl(request['input']);prompts=[]
    for row in inputs:
        if set(row)-{'question','example_id','id'} or not isinstance(row.get('question'),str) or not row['question'].strip():
            raise ValueError('sample-routed JSONL accepts question and optional id/example_id only')
        prompts.append({'question':row['question'],'example_id':str(row.get('example_id',row.get('id',fingerprint(row['question']))))})
    if not prompts:raise ValueError('Empty routed input')
    identity=fingerprint({'bundle':bundle,'inputs':prompts,'budget':request['budget'],'code':file_hash(__file__)})
    if (output/'samples.jsonl').exists() or (output/'metrics.json').exists():
        raise ValueError('sample-routed output exists; choose a new directory')
    from ..backends import make_backend
    backend=make_backend(cfg['backend'],cfg['generation']);runtime=Runtime(bundle,backend)
    samples,metric=execute(runtime,backend,prompts,request['budget'],cfg['router']['runtime_seed'])
    atomic_jsonl(output/'samples.jsonl',samples)
    atomic_json(output/'metrics.json',{'identity':identity,**metric,'mock':cfg['backend']['kind']=='mock'})


def launch(cfg,output,operation,**kwargs):
    import os,subprocess,sys
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    request=output/(operation+'_request.json')
    atomic_json(request,{'output':str(output),'operation':operation,**kwargs})
    env=dict(os.environ)
    env['PYTHONPATH']=str(Path(__file__).resolve().parents[2])+os.pathsep+env.get('PYTHONPATH','')
    python=cfg['router']['python'] or cfg['backend']['python'] or sys.executable
    subprocess.run([python,'-u','-m','adaptive_text.router.runtime_worker',str(request)],env=env,check=True)
