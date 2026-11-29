"""OWT-only in-corpus control with the mixed-domain study's frozen recipe.

OWT is the base model's training corpus; base-training membership is unknown.
No new held-out claim is implied by our document sampling or independent pools.
"""
import argparse
import json
from pathlib import Path
import sys

from ..collection import exclusive
from ..io import atomic_json, read_json, fingerprint
from ..pipeline import _termination_handler
from .config import load, validate

UPSTREAM_RECIPE = 'https://github.com/kuleshov-group/mdlm/blob/master/configs/data/openwebtext.yaml'


def protocol(cfg, reference):
    validate(cfg)
    sources = cfg['data']['sources']
    if (len(sources)!=1 or sources[0]['name']!='owt'
            or sources[0]['dataset']!='Skylion007/openwebtext'
            or sources[0]['config']!='plain_text' or sources[0]['field']!='text'
            or cfg['data']['local_path'] or cfg['data']['manifest_root']):
        raise ValueError('OWT control requires one genuine OWT source and no imported/local cohort')
    result = {'role':'same-corpus control; not certified held-out from base training',
              'base_training_overlap':'unknown; documents may have been used for base training',
              'remaining_shift':'prefix-conditioned single-document windows versus upstream training preprocessing',
              'upstream_recipe_url':UPSTREAM_RECIPE,
              'documents':cfg['data']['per_source'], 'K':cfg['generation']['budgets'],
              'rollouts':cfg['sampling'], 'source':sources[0]}
    if reference is not None:
        reference = Path(reference).resolve()
        old = read_json(reference/'config.resolved.json')
        for section in ['backend','generation','scoring']:
            if cfg[section]!=old[section]:
                raise ValueError(f'OWT control {section} differs from mixed-domain reference')
        if cfg['sampling']['seed'] != old['sampling']['seed']:
            raise ValueError('OWT control sampling seed differs from mixed-domain reference')
        if any(cfg['sampling'][pool] < old['sampling'][pool] for pool in ['est','eval']):
            raise ValueError('OWT control sampling pools cannot be smaller than the reference')
        # A completed study's collection.json repeats all batch prefixes and
        # can be several GB. Its small state already stores the same identity.
        state = reference/'state.json'
        reference_id = (read_json(state)['collection_id'] if state.exists()
                        else read_json(reference/'collection.json')['experiment_id'])
        result['reference'] = {'path':str(reference),
                               'config_hash':fingerprint(old),
                               'collection_id':reference_id,
                               'sampling':old['sampling'],
                               'matched_est_for_comparison':old['sampling']['est']}
    return result


def prepare(cfg, output, reference=None):
    from .artifacts import pins
    from .data import prepare as prepare_data
    output = Path(output)
    note = protocol(cfg,reference)
    with exclusive(output):
        if reference is not None:
            # Copy immutable file manifests, not weights. Preserve exact model,
            # tokenizer and evaluator revisions even if HF main has moved.
            for filename in ['models.json','evaluator_gpt2.json','evaluator_qwen.json']:
                value = read_json(Path(reference)/filename)
                dest = output/filename
                if dest.exists() and read_json(dest)!=value:
                    raise ValueError(f'Existing {filename} differs from frozen reference')
                if not dest.exists(): atomic_json(dest,value)
                if filename.startswith('evaluator_'):
                    evaluator=filename.removeprefix('evaluator_').removesuffix('.json')
                    atomic_json(output/'evaluators'/evaluator/(fingerprint(value)+'.json'),value)
        _,manifest=prepare_data(cfg,output,pins(cfg,output))
        note['data_hash']=manifest['hash']
        note['resolved_data_provenance']=manifest['provenance']
        atomic_json(output/'corpus_control.json',note)
        return note


def run(cfg,output,reference=None,prepare_only=False):
    output=Path(output).resolve()
    with _termination_handler(),exclusive(output/'corpus_control_runner'):
        note=prepare(cfg,output,reference)
        print(json.dumps(note,indent=2),flush=True)
        if prepare_only:
            return note
        from .study import run as collect,score
        from .analysis import analyze
        with exclusive(output):
            atomic_json(output/'corpus_control_state.json',{'phase':'generation_and_gpt2','protocol':note})
        collect(cfg,output,'oracle',resume=True)
        with exclusive(output):
            atomic_json(output/'corpus_control_state.json',{'phase':'qwen','protocol':note})
            score(cfg,output,'qwen')
            analyze(cfg,output,'qwen')
            atomic_json(output/'corpus_control_state.json',{'phase':'complete','protocol':note})
    return note


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/text_owt_only.yaml')
    parser.add_argument('--output',type=Path,default=Path('outputs/text_owt_only'))
    parser.add_argument('--reference-root',type=Path,default=Path('outputs/text_owt_screen'))
    parser.add_argument('--devices',default='[0,1,2,3,4,5,6,7]')
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args(argv)
    try:
        devices=json.loads(args.devices) if args.devices.lstrip().startswith('[') else [int(x) for x in args.devices.split(',')]
        cfg=load(args.config,[f'execution.devices={json.dumps(devices)}'])
        cfg['execution']['python']=sys.executable
        run(cfg,args.output,args.reference_root,args.prepare_only)
        return 0
    except (ValueError,RuntimeError,OSError) as exc:
        print(f'OWT-only control: {exc}',file=sys.stderr)
        return 1


if __name__=='__main__':
    raise SystemExit(main())
