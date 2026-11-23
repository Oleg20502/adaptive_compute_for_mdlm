"""mdlm-text: independent experiment lifecycle, no toy imports."""

import argparse
from pathlib import Path
import subprocess
import sys

from .config import load
from .io import atomic_json


def main(argv=None):
    from .owt.cli import COMMANDS as OWT_COMMANDS, main as owt_main
    effective = sys.argv[1:] if argv is None else argv
    if effective and effective[0] in OWT_COMMANDS:
        return owt_main(effective)
    from .router.study import COMMANDS
    parser = argparse.ArgumentParser(description="Frozen text-DLM oracle allocation experiments")
    parser.add_argument("command", choices=["audit", "prepare-data", "benchmark", "collect",
                                           "score", "analyze-oracle", "run-oracle-study", "prepare-dev-extension", "run-dev-extension",
                                           "prepare-train-factorial", "run-train-factorial", "run-factorial-epochs", "run-router-boosting", "run-router-small-mlp",
                                           "run-router-blend", "run-router-dropout", "run-mdlm-study", "run-mdlm-router-study", "run-mdlm-stochastic-study", *COMMANDS, *sorted(OWT_COMMANDS)])
    parser.add_argument("--config", help="YAML configuration; paths are relative to current directory")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--resume", action="store_true", help="Resume/extend collection")
    parser.add_argument('--stage', choices=['smoke', 'screen', 'oracle'], help='run-mdlm-study stage')
    parser.add_argument("--source-root", type=Path, help="Completed Phase-0 source; for trajectory/regularization/gain-study/dev-extension, a completed router study")
    parser.add_argument("--policy", type=Path, help="Frozen selected_policy.json for sample-routed")
    parser.add_argument("--input", type=Path, help="Gold-free question JSONL for sample-routed")
    parser.add_argument("--budget", type=float, default=64, help="Frozen routed policy budget")
    args = parser.parse_args(argv)
    try:
        cfg = load(args.config, args.overrides)
        args.output.mkdir(parents=True, exist_ok=True)
        if args.command=='run-mdlm-stochastic-study':
            from .stochastic_mdlm_study import run
            source=args.source_root or cfg['stochastic_mdlm']['source_root']
            result=run(cfg,source,args.output,args.resume,args.stage or 'oracle')
            print(f"run-mdlm-stochastic-study: {result['phase']}; artifacts: {args.output}")
            return 0
        if args.command=='run-mdlm-router-study':
            from .mdlm_router_study import run
            source=args.source_root or cfg['mdlm_router']['source_root']
            result=run(cfg,source,args.output,args.resume)
            print(f"run-mdlm-router-study: {result['phase']}; artifacts: {args.output}")
            return 0
        if args.command == 'run-mdlm-study':
            from .mdlm_study import run
            result = run(cfg, args.output, args.stage, args.resume)
            print(f"run-mdlm-study: {result['phase']}; artifacts: {args.output}")
            return 0
        if args.command in {'run-router-blend','run-router-dropout'}:
            from .mlp_followups import run
            if args.source_root is None:raise ValueError('MLP followup requires completed train factorial as --source-root')
            run(cfg,args.source_root,args.output,'blend' if args.command=='run-router-blend' else 'dropout')
            print(f"{args.command}: completed; artifacts: {args.output}")
            return 0
        if args.command == 'run-router-small-mlp':
            from .small_mlp import run
            if args.source_root is None:raise ValueError('Small MLP requires a completed train factorial as --source-root')
            run(cfg,args.source_root,args.output)
            print(f"{args.command}: completed; artifacts: {args.output}")
            return 0
        if args.command == 'run-router-boosting':
            from .boosting_study import run
            if args.source_root is None:raise ValueError('Boosting requires a completed train factorial as --source-root')
            run(cfg,args.source_root,args.output)
            print(f"{args.command}: completed; artifacts: {args.output}")
            return 0
        if args.command == 'run-factorial-epochs':
            from .factorial_epochs import run
            if args.source_root is None:raise ValueError('Epoch study requires a completed train factorial as --source-root')
            run(cfg,args.source_root,args.output)
            print(f"{args.command}: completed; artifacts: {args.output}")
            return 0
        if args.command in {'prepare-train-factorial','run-train-factorial'}:
            from .train_factorial import run
            if args.source_root is None:raise ValueError('Train factorial requires a completed router study as --source-root')
            result=run(cfg,args.source_root,args.output,prepare_only=args.command=='prepare-train-factorial',resume=args.resume)
            print(f"{args.command}: {result}")
            return 0
        if args.command in {'prepare-dev-extension','run-dev-extension'}:
            from .dev_extension import run
            if args.source_root is None:raise ValueError('Dev extension requires --source-root pointing to a completed router study')
            result=run(cfg,args.source_root,args.output,prepare_only=args.command=='prepare-dev-extension',resume=args.resume)
            print(f"{args.command}: {result}")
            return 0
        if args.command in COMMANDS:
            from .router.study import run
            run(args.command,cfg,args.output,args.source_root,args.resume,args.policy,args.input,args.budget)
            print(f"{args.command}: completed; artifacts: {args.output}")
            return 0
        if args.command == "audit":
            from .runtime import audit
            result = audit(cfg, args.output)
            print(f"generation ready: {result['ready_generation']}; scoring ready: {result['ready_scoring']}")
            return 0 if result["ready_generation"] and result["ready_scoring"] else 2
        if args.command == "prepare-data":
            from .collection import exclusive
            from .data import prepare
            with exclusive(args.output):
                result = prepare(cfg, args.output)
                atomic_json(args.output / "config.prepared.json", cfg)
            print(result["counts"])
        elif args.command == "benchmark":
            from .runtime import benchmark
            benchmark(cfg, args.output)
        elif args.command == "collect":
            from .collection import collect
            collect(cfg, args.output, resume=args.resume)
        elif args.command == "score":
            from .scoring import score
            score(cfg, args.output)
        elif args.command == "analyze-oracle":
            from .analysis import analyze
            analyze(cfg, args.output)
        elif args.command == "run-oracle-study":
            from .pipeline import run_oracle_study
            run_oracle_study(cfg, args.output, resume=args.resume)
        print(f"{args.command}: completed; artifacts: {args.output}")
        return 0
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        print(f"mdlm-text: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
