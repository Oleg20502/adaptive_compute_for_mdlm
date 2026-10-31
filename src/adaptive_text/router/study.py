"""Phase-1 orchestration. Official test is deliberately not a study stage."""
from pathlib import Path

from ..collection import exclusive
from ..io import atomic_json, read_json
from .data import prepare, collect_labels
from .features import cache_features
from .models import train
from .policy import calibrate_models
from .report import analyze
from .runtime import launch

COMMANDS=['prepare-router-loss-study','run-router-loss-study','run-router-gain-study','run-router-regularization','run-router-trajectory','collect-router-labels','cache-router-features','train-router','calibrate-router',
          'analyze-router','benchmark-routed','sample-routed','run-router-study']


def run(command,cfg,output,source=None,resume=False,policy=None,inputs=None,budget=64):
    output=Path(output)
    with exclusive(output):
        if command in {'prepare-router-loss-study','run-router-loss-study'}:
            from .loss_study import run as loss_study
            if source is None:raise ValueError('Loss study requires --source-root pointing to a completed router study')
            return loss_study(cfg,source,output,prepare_only=command=='prepare-router-loss-study')
        if command=='run-router-gain-study':
            from .direct_gain import run as gain_study
            if source is None:raise ValueError('Gain study requires --source-root pointing to a completed router study')
            return gain_study(cfg,source,output)
        if command=='run-router-regularization':
            from .regularization import run as regularization
            if source is None:raise ValueError('Regularization requires --source-root pointing to a completed router study')
            return regularization(cfg,source,output)
        if command=='run-router-trajectory':
            from .trajectory import run as trajectory
            if source is None:raise ValueError('Trajectory requires --source-root pointing to a completed router study')
            return trajectory(cfg,source,output)
        if command=='sample-routed':
            policy=policy or cfg['router']['policy']
            inputs=inputs or cfg['router']['input']
            if not policy or not inputs:raise ValueError('sample-routed requires --policy and --input')
            frozen=read_json(policy)
            launch(frozen['cfg'],output,'sample',policy=str(Path(policy).resolve()),
                   input=str(Path(inputs).resolve()),budget=budget)
            return
        if source is None:raise ValueError('Router stages require --source-root pointing to completed Phase 0')
        prepare(cfg,source,output)
        atomic_json(output/'config.resolved.json',cfg)
        all_stages=command=='run-router-study'
        state={'command':command,'phase':'preflight','complete':False}
        def phase(name):
            state['phase']=name;atomic_json(output/'study.json',state)
            print('router study: '+name,flush=True)
        try:
            if all_stages or command=='train-router':
                import sklearn
                import torch
                if cfg['router']['device']=='cuda' and not torch.cuda.is_available():
                    raise RuntimeError('The CLI training interpreter has no CUDA; invoke it with the prepared backend venv')
            # Fail on encoder/dependency/length problems before the large label job.
            if all_stages or command=='cache-router-features':
                phase('features');cache_features(cfg,output)
            if all_stages or command=='collect-router-labels':
                phase('collecting-and-scoring-labels');collect_labels(cfg,source,output,resume)
            if all_stages or command=='train-router':
                phase('training');train(cfg,output)
            if all_stages or command=='calibrate-router':
                phase('calibrating');calibrate_models(cfg,output)
            if all_stages or command=='analyze-router':
                phase('analyzing');analyze(cfg,output)
            if command=='benchmark-routed' or (all_stages and cfg['router']['benchmark']):
                phase('runtime-benchmark');launch(cfg,output,'benchmark')
            state.update(phase='complete',complete=True)
            atomic_json(output/'study.json',state)
        except BaseException as exc:
            state.update(complete=False,error=f'{type(exc).__name__}: {exc}')
            atomic_json(output/'study.json',state)
            raise
