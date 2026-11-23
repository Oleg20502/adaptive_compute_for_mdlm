"""OWT commands routed before the legacy GSM8K configuration loader."""
import argparse
from pathlib import Path
import sys
import subprocess
from .config import load
from ..collection import exclusive
from ..pipeline import _termination_handler

COMMANDS={'prepare-continuation-data','run-owt-study','score-continuations','analyze-continuation-oracle'}


def main(argv=None):
    parser=argparse.ArgumentParser(description='Frozen OWT MDLM continuation study')
    parser.add_argument('command',choices=sorted(COMMANDS))
    parser.add_argument('--config')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--set',dest='overrides',action='append',default=[])
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--stage',choices=['smoke','screen','oracle'],default='screen')
    parser.add_argument('--evaluator',choices=['gpt2','qwen'],default='gpt2')
    parser.add_argument('--benchmark-only',action='store_true')
    args=parser.parse_args(argv)
    try:
        cfg=load(args.config,args.overrides)
        if args.command=='run-owt-study':
            from .study import run
            run(cfg,args.output,args.stage,args.resume,args.benchmark_only)
        else:
            with _termination_handler(),exclusive(args.output):
                if args.command=='prepare-continuation-data':
                    from .artifacts import pins
                    from .data import prepare
                    prepare(cfg,args.output,pins(cfg,args.output))
                elif args.command=='score-continuations':
                    from .study import score
                    score(cfg,args.output,args.evaluator)
                else:
                    from .analysis import analyze
                    analyze(cfg,args.output,args.evaluator)
        print(f'{args.command}: artifacts in {args.output}')
        return 0
    except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as exc:
        print(f'mdlm-text OWT: {exc}',file=sys.stderr)
        return 1
