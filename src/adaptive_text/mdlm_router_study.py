"""User-run greedy MDLM label collection and a small two-grid router sweep."""
from contextlib import ExitStack
from copy import deepcopy
import fcntl
import os
from pathlib import Path
import time

from .collection import exclusive
from .io import atomic_json, environment, file_hash, fingerprint, read_json
from .mdlm_router_data import prepare_cache, source_inputs
from .mdlm_router_heads import train, select, variants


def run(cfg,source,output,resume=False):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch
    from .mdlm_router_eval import evaluate
    cfg=deepcopy(cfg)
    n=cfg['mdlm_router']['train_questions']
    cfg['router'].update(questions=n,rollouts=1,train_sizes=[n],sample_sizes=[1],
                         epochs=max(cfg['mdlm_router']['checkpoints']))
    if len(cfg['router']['seeds'])!=len(set(cfg['router']['seeds'])):
        raise ValueError('MDLM router seeds must be distinct')
    source=Path(source).resolve();output=Path(output).resolve()
    cache=Path(cfg['mdlm_router']['cache_root']).resolve() if cfg['mdlm_router']['cache_root'] else output
    if source==output or source in output.parents or output in source.parents:
        raise ValueError('Keep MDLM router output separate from oracle input')
    if cache!=output and (cache in output.parents or output in cache.parents):
        raise ValueError('Keep reused cache and new router output as separate directories')
    with exclusive(output),ExitStack() as stack:
        for root in sorted({source,source/'oracle',cache}-{output}):
            if not root.exists():raise ValueError('MDLM router source/cache missing: '+str(root))
            handle=stack.enter_context((root/'.writer.lock').open('r'))
            fcntl.flock(handle,fcntl.LOCK_SH|fcntl.LOCK_NB)
        marker=output/'identity.json'
        if marker.exists() and not resume:raise ValueError('Router study exists; pass --resume')
        # Completed, hash-checked labels/features need no new generation. Keep
        # head-only followups usable after adding a separate sampler backend.
        inputs=source_inputs(source,check_generation=not (cache/'data_ready.json').exists())
        paths=[Path(__file__),Path(__file__).with_name('mdlm_router_data.py'),
               Path(__file__).with_name('mdlm_router_heads.py'),Path(__file__).with_name('mdlm_router_eval.py'),
               Path(__file__).with_name('mdlm_router_plots.py'),Path(__file__).parent/'router/models.py',
               Path(__file__).parent/'router/features.py',Path(__file__).parent/'router/policy.py',
               Path(__file__).with_name('deterministic_allocation.py')]
        identity=fingerprint({'source':inputs['hashes'],'config':cfg,'torch':torch.__version__,
                              'code':{p.name:file_hash(p) for p in paths}})
        if marker.exists() and read_json(marker)['identity']!=identity:
            raise ValueError('MDLM router data/config/code changed; use new output and reuse cache_root')
        atomic_json(marker,{'identity':identity,'source':inputs['hashes']})
        atomic_json(output/'config.resolved.json',cfg)
        state={'identity':identity,'complete':False,'phase':'features-and-labels','source':str(source)}
        atomic_json(output/'study.json',state)
        started=time.perf_counter()
        try:
            data=prepare_cache(cfg,inputs,output,resume)
            atomic_json(output/'data_reference.json',{'cache_root':str(data['cache']),
                        'identity':data['identity'],'data_ready_sha256':file_hash(data['cache']/'data_ready.json')})
            atomic_json(output/'environment.json',environment())
            state.update(phase='training',train_questions=len(data['targets']),rollouts=1,
                         trajectories=2*len(variants(cfg['mdlm_router']))*len(cfg['router']['seeds']))
            atomic_json(output/'study.json',state)
            train(cfg,data,output,identity)
            frozen=select(cfg,data,output)
            state['phase']='selected-evaluation';atomic_json(output/'study.json',state)
            evaluate(cfg,data,output,frozen)
            state.update(phase='complete',complete=True,wall_seconds=time.perf_counter()-started)
            atomic_json(output/'study.json',state)
            return state
        except BaseException as exc:
            state.update(phase='failed',error=f'{type(exc).__name__}: {exc}')
            atomic_json(output/'study.json',state)
            raise
