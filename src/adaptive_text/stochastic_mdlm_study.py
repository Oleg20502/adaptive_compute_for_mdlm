"""User-run stochastic-confidence oracle: smoke, benchmark, frozen time plan."""
from contextlib import ExitStack
from copy import deepcopy
import fcntl
import math
from pathlib import Path
import time

from .collection import exclusive, worker_request
from .data import generation_view
from .io import atomic_json, file_hash, fingerprint, read_json
from .mdlm_data import immutable_json, validate_parts


def plan_time(cfg,benchmark):
    settings=cfg['stochastic_mdlm'];size=cfg['generation']['batch_size']
    seconds=[]
    for k in cfg['generation']['budgets']:
        row=next((r for r in benchmark['measurements'] if r['batch_size']==size and r['K']==k),None)
        if row is None or row['status']!='ok' or row['batch_seconds']<=0:
            raise ValueError('Configured fixed batch failed benchmark; choose a smaller batch and new output')
        if row['actual_nfe']!=k:raise ValueError('Benchmark actual NFE differs from K')
        seconds.append(row['batch_seconds'])
    round_seconds=2*math.ceil(settings['questions']/size)*sum(seconds)
    available=(settings['target_hours']-settings['reserve_hours'])*3600
    upper=min(cfg['sampling']['est'],cfg['sampling']['eval'])
    multiple=settings['rollout_multiple']
    s=min(upper,int(available/(round_seconds*settings['safety_factor'])))//multiple*multiple
    if s<settings['min_rollouts']:
        raise ValueError('Time plan cannot fit minimum est/eval rollouts; inspect benchmark or increase target_hours')
    return {'est':s,'eval':s,'questions':settings['questions'],'K':cfg['generation']['budgets'],
            'batch_size':size,'target_hours':settings['target_hours'],
            'nominal_gpu_hours':round_seconds*s/3600,
            'conservative_total_hours':round_seconds*s*settings['safety_factor']/3600+settings['reserve_hours'],
            'safety_factor':settings['safety_factor'],'reserve_hours':settings['reserve_hours'],
            'outputs':settings['questions']*len(seconds)*2*s,
            'selection':'Largest balanced pool size, multiple of configured rollout_multiple, within timing estimate and requested upper bounds; no accuracy used.',
            'note':'Throughput extrapolation, not a deadline guarantee. Batch and attention never change automatically.'}


def smoke_finalize(cfg,output,*,_locked=False):
    from .analysis import utility_table
    manifest,pools,costs,statuses,flags=utility_table(output)
    if costs.tolist()!=cfg['generation']['budgets'] or flags.get('remaining_mask',0) or flags.get('prefix_changed',0):
        raise RuntimeError('Stochastic smoke NFE/prefix/MASK checks failed')
    result={'complete':True,'outputs':sum(a.size for a in pools.values()),'K':costs.tolist(),
            'rollouts':manifest['rollouts'],'statuses':statuses,'flags':flags}
    atomic_json(Path(output)/'smoke_checks.json',result)
    return result


def preparation(cfg,source,output):
    root=source/'oracle';frozen=source/'frozen_data.json'
    if not read_json(source/'study.json')['complete']:raise ValueError('Source greedy oracle is incomplete')
    manifest=read_json(root/'collection.json');snapshot=read_json(frozen)
    validate_parts(snapshot['parts'],snapshot['cohorts'])
    if file_hash(frozen)!=manifest['identity']['data_manifest']['provenance']['snapshot_sha256']:
        raise ValueError('Source frozen question snapshot hash mismatch')
    if manifest['example_ids']!=[r['example_id'] for r in snapshot['parts']['dev']]:
        raise ValueError('Source must cover full frozen dev in original order')
    saved=read_json(root/'config.resolved.json');backend=read_json(root/'backend.json')
    if saved['generation']['sampler']!='confidence_argmax':raise ValueError('Expected completed greedy MDLM source')
    if backend['kind']!='mock':
        spec=read_json(saved['backend']['checkpoint_manifest'])
        if backend['checkpoint_sha256']!=spec['sha256'] or backend['tokenizer_sha256']!=spec['tokenizer_content_hash']:
            raise ValueError('Source checkpoint/tokenizer differs from pinned MDLM')
    n=cfg['stochastic_mdlm']['questions'];smoke=cfg['stochastic_mdlm']['smoke_questions']
    if n>len(snapshot['parts']['dev']) or smoke>len(snapshot['cohorts']['legacy']):
        raise ValueError('Requested main/smoke exceeds protected dev/legacy')
    active=deepcopy(saved)
    active['stochastic_mdlm']=deepcopy(cfg['stochastic_mdlm'])
    active['stochastic_mdlm']['source_root']=str(source)
    for key in ['sampler','budgets','batch_size','confidence_chunk_size','use_float64','temperature']:
        active['generation'][key]=deepcopy(cfg['generation'][key])
    active['sampling']=deepcopy(cfg['sampling']);active['allocation']=deepcopy(cfg['allocation'])
    active['benchmark']=deepcopy(cfg['benchmark']);active['pipeline']=deepcopy(cfg['pipeline'])
    active['backend']['probe_determinism']=False
    active['data'].update(source='prepared',path=str(output/'frozen_data.json'),split='dev',questions=n)
    active['scoring']['workers']=cfg['scoring']['workers']
    immutable_json(output/'frozen_data.json',snapshot)
    paths=[frozen,source/'study.json',root/'collection.json',root/'config.resolved.json',root/'backend.json']
    return active,{str(p):file_hash(p) for p in paths},snapshot


def run(cfg,source,output,resume=False,stage='oracle'):
    if stage not in {'smoke','oracle'}:raise ValueError('Stochastic MDLM supports --stage smoke or oracle')
    if cfg['generation']['sampler']!='confidence_categorical' or cfg['sampling']['protocol']!='stochastic':
        raise ValueError('Stochastic MDLM requires confidence_categorical / stochastic protocol')
    if cfg['sampling']['est']!=cfg['sampling']['eval']:raise ValueError('Time-planned study requires balanced est/eval upper bounds')
    if cfg['generation']['budgets'] not in ([32,64,128],[32,64,128,256]) or not {48,64,80}.issubset(cfg['allocation']['budgets']):
        raise ValueError('Study requires K32/64/128 (optionally256) and analysis caps48/64/80')
    source=Path(source).resolve();output=Path(output).resolve()
    if source==output or source in output.parents or output in source.parents:raise ValueError('Keep output separate from greedy source')
    with exclusive(output),ExitStack() as stack:
        for folder in [source,source/'oracle']:
            h=stack.enter_context((folder/'.writer.lock').open('r'))
            fcntl.flock(h,fcntl.LOCK_SH|fcntl.LOCK_NB)
        marker=output/'identity.json'
        if marker.exists() and not resume:raise ValueError('Study exists; pass --resume')
        active,hashes,snapshot=preparation(cfg,source,output)
        names=['stochastic_mdlm_study.py','stochastic_confidence.py','mdlm_stochastic_analysis.py',
            'backends.py','attention.py','worker.py','collection.py','io.py','data.py','mdlm_data.py',
            'mdlm_preflight.py','mdlm_checkpoint.py','runtime.py','pipeline.py','scoring.py',
            'sandbox.py','sandbox_runner.py','sandbox_client.py','sandbox_checks.py',
            'allocation.py','deterministic_allocation.py','analysis.py']
        identity=fingerprint({'config':active,'source':hashes,
            'code':{name:file_hash(Path(__file__).with_name(name)) for name in names}})
        if marker.exists() and read_json(marker)['identity']!=identity:
            raise ValueError('Stochastic MDLM config/data/code changed; use a new output')
        atomic_json(marker,{'identity':identity,'source':hashes})
        atomic_json(output/'config.resolved.json',active)
        state={'identity':identity,'complete':False,'phase':'preflight','stage':stage}
        atomic_json(output/'study.json',state);start=time.perf_counter()
        try:
            from .runtime import audit,benchmark
            from .pipeline import run_collection
            from .mdlm_stochastic_analysis import analyze
            ready=audit(active,output/'audit')
            if not ready['ready_generation'] or not ready['ready_scoring']:raise RuntimeError('Readiness audit failed; inspect audit/audit.json')
            request={'backend':active['backend'],'generation':active['generation'],
                     'groups':{name:generation_view(rows) for name,rows in snapshot['parts'].items()},
                     'output':str(output/'preflight.json')}
            atomic_json(output/'preflight_request.json',request)
            if active['backend']['kind']=='mock':
                from .mdlm_preflight import run as preflight
                preflight(request)
            else:
                import os,subprocess
                env=dict(os.environ);env['PYTHONPATH']=str(Path(__file__).resolve().parents[1])+os.pathsep+env.get('PYTHONPATH','')
                subprocess.run([active['backend']['python'],'-m','adaptive_text.mdlm_preflight',str(output/'preflight_request.json')],env=env,check=True)
            smoke=deepcopy(active)
            smoke['data']['questions']=active['stochastic_mdlm']['smoke_questions']
            smoke['sampling'].update(est=1,eval=1)
            state['phase']='smoke';atomic_json(output/'study.json',state)
            run_collection(smoke,output/'smoke',resume=resume,finalize=smoke_finalize)
            bench=deepcopy(smoke);bench['benchmark']['batch_sizes']=[active['generation']['batch_size']]
            if not (output/'benchmark/benchmark.json').exists():benchmark(bench,output/'benchmark')
            if not (output/'probe/probe.json').exists():
                request={'operation':'stochastic_probe','backend':active['backend'],'generation':active['generation'],
                    'seed':active['sampling']['seed'],'prompts':generation_view(snapshot['parts']['dev'][:active['generation']['batch_size']]),
                    'output':str(output/'probe')}
                if active['backend']['kind']=='mock':
                    from .backends import MockBackend
                    from .stochastic_confidence import probe
                    atomic_json(output/'probe/probe.json',probe(MockBackend(active['backend'],active['generation']),request['prompts'],active['generation']['budgets'][0],request['seed']))
                else:
                    (output/'probe').mkdir(exist_ok=True);worker_request(active,output/'probe',request)
            if not read_json(output/'probe/probe.json')['same_seed_reproduces']:raise RuntimeError('Seed reproducibility probe failed')
            timing=read_json(output/'benchmark/benchmark.json');choice=plan_time(active,timing)
            choice['benchmark_sha256']=file_hash(output/'benchmark/benchmark.json')
            immutable_json(output/'main_plan.json',choice)
            state['plan']=choice;state['phase']='ready-for-oracle';atomic_json(output/'study.json',state)
            print(f"Stochastic time plan: est={choice['est']}, eval={choice['eval']}, outputs={choice['outputs']}; estimated total {choice['conservative_total_hours']:.2f} h",flush=True)
            if stage=='smoke':return state
            main=deepcopy(active);main['sampling'].update(est=choice['est'],eval=choice['eval'])
            state['phase']='oracle';atomic_json(output/'study.json',state)
            run_collection(main,output/'oracle',resume=resume,finalize=analyze)
            state.update(complete=True,phase='complete',wall_seconds=time.perf_counter()-start)
            atomic_json(output/'study.json',state)
            return state
        except BaseException as exc:
            state.update(phase='failed',error=f'{type(exc).__name__}: {exc}')
            atomic_json(output/'study.json',state);raise
