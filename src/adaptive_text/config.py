"""Independent text configs. Paths are relative to the invoking directory."""

from copy import deepcopy
import json
from pathlib import Path
import sys

import yaml


DEFAULTS = {
    "backend": {"kind": "mock", "python": sys.executable, "upstream_root": None,
                "checkpoint": None, "tokenizer": "HuggingFaceTB/SmolLM-135M",
                "upstream_commit": None, "overrides": [], "attention": "sdpa", "fa3_path": None,
                "sdpa_backend": "flash_math", "checkpoint_manifest": None,
                "tokenizer_revision": None, "probe_determinism": False},
    "data": {"source": "mock", "path": None, "test_path": None,
             "dataset": "openai/gsm8k", "revision": "main", "seed": 4101,
             "dev_size": 512, "calibration_size": 512, "train_size": 4000,
             "split": "dev", "questions": 32},
    "generation": {"sampler": "ancestral", "budgets": [32, 64, 128], "batch_size": 8,
                   "length": 512, "precision": "upstream", "separator": "\\n",
                   "temperature": 1.0, "p_nucleus": 1.0, "use_float64": True,
                   "confidence_chunk_size": 256},
    "sampling": {"protocol": "stochastic", "seed": 5101, "est": 1, "eval": 1},
    "pipeline": {"parallel_scoring": True, "poll_seconds": 1.0, "progress_seconds": 30.0},
    "scoring": {"executor": "mock", "runtime": "docker",
                "image": "adaptive-text-scorer:1", "upstream_scorer": None,
                "timeout": 5.0, "workers": 2, "memory": "512m",
                "python": sys.executable, "memory_mb": 512, "output_bytes": 65536,
                "startup_timeout": 30.0},
    "allocation": {"budgets": list(range(32, 129, 4)), "bootstrap": 2000,
                   "seed": 6101, "est_sizes": [1, 2, 4, 8, 16, 32, 64]},
    "benchmark": {"batch_sizes": [1, 2, 4, 8, 16, 32], "warmup": 1, "repeats": 3},
    "dev_extension": {"questions": 2048},
    "train_factorial": {"questions": 4096, "eval_root": None, "new_eval_features": None, "fit": True},
    "boosting": {"depths": [2, 4, 6], "l2_leaf_regs": [10., 30.], "checkpoints": [100, 300, 1000],
                 "learning_rate": .03, "threads": 8, "border_count": 128},
    "small_mlp": {"hidden_sizes": [16, 32], "weight_decays": [.001, .01, .1],
                  "checkpoints": [25, 50, 100, 200, 400]},
    "mlp_followup": {"reference_root": "outputs/text_router_small_mlp", "dropouts": [0., .1, .3, .5],
                     "blend_weights": [0., .1, .25, .5, .75, 1.]},
    "mdlm": {"source_root": "outputs/text_train_factorial", "dev_root": "outputs/text_dev2048_eval128",
             "download_checkpoint": True, "smoke_questions": 32, "screen_questions": 128,
             "oracle_questions": 2048},
    "mdlm_router": {"source_root": "outputs/text_mdlm_oracle_k256", "cache_root": None,
                    "train_questions": 4096, "checkpoints": [10, 25, 50, 100, 200],
                    "linear_bce_decays": [.001, .01, .1], "linear_other_decay": .01,
                    "mlp_hidden_sizes": [16, 32], "mlp_dropouts": [.1, .5], "mlp_decay": .1,
                    "other_losses": ["mse", "bce_gain", "gain"], "gain_alpha": 1.},
    "stochastic_mdlm": {"source_root": "outputs/text_mdlm_oracle_k256", "questions": 2048,
                        "smoke_questions": 64, "target_hours": 52., "reserve_hours": .5,
                        "safety_factor": 1.1, "rollout_multiple": 8, "min_rollouts": 8},
}

# Router-only settings are deliberately absent from generation identity.
from .router.config import DEFAULTS as ROUTER_DEFAULTS
DEFAULTS["router"] = ROUTER_DEFAULTS


def merge(base, update):
    result = deepcopy(base)
    for key, value in update.items():
        if key not in result:
            raise ValueError(f"Unknown text configuration key: {key}")
        if isinstance(result[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"Expected mapping: {key}")
            result[key] = merge(result[key], value)
        else:
            result[key] = value
    return result


def load(path=None, overrides=()):
    if path:
        source = Path(path)
        values = json.loads(source.read_text()) if source.suffix == '.json' else yaml.safe_load(source.read_text())
        cfg = merge(DEFAULTS, values or {})
    else:
        cfg = deepcopy(DEFAULTS)
    for arg in overrides:
        key, value = arg.split("=", 1)
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = node[part]
        if parts[-1] not in node:
            raise ValueError(f"Unknown override: {key}")
        node[parts[-1]] = yaml.safe_load(value)
    validate(cfg)
    return cfg


def validate(cfg):
    # Historical resolved configs predate optional experiment sections (e.g.
    # mdlm_router). Validate those against today's defaults without mutating
    # saved settings or the generation identity used by resumable collections.
    cfg = merge(DEFAULTS, cfg)
    import math
    sm=cfg['stochastic_mdlm']
    for key in ['questions','smoke_questions','rollout_multiple','min_rollouts']:
        if type(sm[key]) is not int or sm[key]<1:raise ValueError('Invalid stochastic_mdlm '+key)
    for key in ['target_hours','reserve_hours','safety_factor']:
        if type(sm[key]) not in {int,float} or not math.isfinite(sm[key]) or sm[key]<0:
            raise ValueError('Invalid stochastic_mdlm '+key)
    if sm['target_hours']<=sm['reserve_hours'] or sm['safety_factor']<1:
        raise ValueError('Stochastic time budget must exceed reserve; safety factor must be >=1')
    mr=cfg['mdlm_router']
    for key in ['checkpoints','mlp_hidden_sizes']:
        if (not mr[key] or mr[key]!=sorted(set(mr[key]))
                or any(type(v) is not int or v<1 for v in mr[key])):
            raise ValueError('Invalid MDLM router '+key)
    for key in ['linear_bce_decays','mlp_dropouts']:
        if (not mr[key] or mr[key]!=sorted(set(mr[key]))
                or any(type(v) not in {int,float} or not math.isfinite(v) or v<0
                       or (key=='mlp_dropouts' and v>=1) for v in mr[key])):
            raise ValueError('Invalid MDLM router '+key)
    if type(mr['train_questions']) is not int or mr['train_questions']<2:
        raise ValueError('Invalid MDLM router train_questions')
    if (len(mr['other_losses'])!=len(set(mr['other_losses']))
            or set(mr['other_losses'])-{'mse','bce_gain','gain'}):
        raise ValueError('Invalid MDLM router other_losses')
    for key in ['linear_other_decay','mlp_decay','gain_alpha']:
        if type(mr[key]) not in {int,float} or not math.isfinite(mr[key]) or mr[key]<0:
            raise ValueError('Invalid MDLM router '+key)
    if mr['gain_alpha']==0 and set(mr['other_losses'])&{'bce_gain','gain'}:
        raise ValueError('MDLM router gain_alpha must be positive')
    follow=cfg['mlp_followup']
    for key in ['dropouts','blend_weights']:
        values=follow[key]
        if (not values or values!=sorted(set(values)) or any(type(v) not in {int,float} or not math.isfinite(v)
                or v<0 or v>1 or (key=='dropouts' and v==1) for v in values)):
            raise ValueError('Invalid MLP followup '+key)
    if not {0,1}.issubset(follow['blend_weights']):raise ValueError('Blend grid must include both endpoints')
    mlp=cfg['small_mlp']
    for key in ['hidden_sizes','checkpoints']:
        if not mlp[key] or mlp[key]!=sorted(set(mlp[key])) or any(type(v) is not int or v<1 for v in mlp[key]):
            raise ValueError('Invalid small MLP '+key)
    if (not mlp['weight_decays'] or len(set(mlp['weight_decays']))!=len(mlp['weight_decays'])
            or any(type(v) not in {int,float} or not math.isfinite(v) or v<0 for v in mlp['weight_decays'])):
        raise ValueError('Invalid small MLP decay')
    boost=cfg['boosting']
    for key in ['depths','checkpoints']:
        if not boost[key] or boost[key]!=sorted(set(boost[key])) or any(type(v) is not int or v<1 for v in boost[key]):
            raise ValueError('Invalid boosting '+key)
    if max(boost['depths'])>16:raise ValueError('Boosting depth exceeds16')
    if (not boost['l2_leaf_regs'] or len(set(boost['l2_leaf_regs']))!=len(boost['l2_leaf_regs'])
            or any(type(v) not in {int,float} or not math.isfinite(v) or v<=0 for v in boost['l2_leaf_regs'])):
        raise ValueError('Invalid boosting L2')
    if any(type(boost[k]) is not int or boost[k]<1 for k in ['threads','border_count']):raise ValueError('Invalid boosting thread/border count')
    if type(boost['learning_rate']) not in {int,float} or not math.isfinite(boost['learning_rate']) or not 0<boost['learning_rate']<=1:
        raise ValueError('Invalid boosting learning rate')
    factorial=cfg['train_factorial']
    if type(factorial['questions']) is not int or factorial['questions']<1 or type(factorial['fit']) is not bool:
        raise ValueError('Invalid train factorial question count/fit setting')
    if type(cfg['dev_extension']['questions']) is not int or cfg['dev_extension']['questions']<1:
        raise ValueError('Extended dev question count must be positive')
    pipeline = cfg["pipeline"]
    if (type(pipeline["parallel_scoring"]) is not bool
            or any(type(pipeline[key]) not in {int, float} or not 0 < pipeline[key] < float("inf")
                   for key in ["poll_seconds", "progress_seconds"])):
        raise ValueError("Invalid pipeline parallel_scoring or polling/progress interval")
    b, d, g, s, sc, a = (cfg[k] for k in
                          ["backend", "data", "generation", "sampling", "scoring", "allocation"])
    if b["kind"] not in {"mock", "sflm"} or d["source"] not in {"mock", "local", "gsm8k", "prepared"}:
        raise ValueError("Unknown backend or data source")
    if g['sampler'] not in {'ancestral', 'confidence_argmax', 'confidence_categorical'}:
        raise ValueError('Unknown generation.sampler')
    if s['protocol'] not in {'stochastic', 'deterministic'}:
        raise ValueError('Unknown sampling.protocol')
    if (g['sampler'] == 'confidence_argmax') != (s['protocol'] == 'deterministic'):
        raise ValueError('confidence_argmax requires deterministic protocol; other samplers require stochastic')
    if s['protocol'] == 'deterministic' and (s['est'] != 0 or s['eval'] != 0):
        raise ValueError('Deterministic protocol has one named pool; est/eval must both be zero')
    if g['sampler'] == 'confidence_argmax' and (g['temperature'] != 1 or g['p_nucleus'] != 1):
        raise ValueError('Argmax confidence does not accept temperature/top-p tuning')
    if g['sampler']=='confidence_categorical' and (type(g['temperature']) not in {int,float}
            or not math.isfinite(g['temperature']) or g['temperature']<=0 or g['p_nucleus']!=1):
        raise ValueError('Categorical confidence requires positive finite temperature and top-p=1')
    if type(g['confidence_chunk_size']) is not int or g['confidence_chunk_size']<1:
        raise ValueError('Invalid confidence_chunk_size')
    if type(b['probe_determinism']) is not bool:
        raise ValueError('Invalid backend.probe_determinism')
    md = cfg['mdlm']
    if (type(md['download_checkpoint']) is not bool or
            any(type(md[k]) is not int or md[k] < 1 for k in
                ['smoke_questions', 'screen_questions', 'oracle_questions'])):
        raise ValueError('Invalid MDLM study settings')
    if not isinstance(b["overrides"], list) or any(not isinstance(v, str) for v in b["overrides"]):
        raise ValueError("backend.overrides must be a list of Hydra override strings")
    if b["attention"] not in {"sdpa", "fa3"}:
        raise ValueError("backend.attention must be sdpa or fa3")
    if b["sdpa_backend"] not in {"auto", "flash_math", "math"}:
        raise ValueError("backend.sdpa_backend must be auto, flash_math or math")
    if sc["executor"] not in {"mock", "docker", "landlock"}:
        raise ValueError("Scoring executor must be mock, docker or landlock")
    if (type(sc["memory_mb"]) is not int or sc["memory_mb"] < 128
            or type(sc["output_bytes"]) is not int or sc["output_bytes"] < 1024
            or sc["startup_timeout"] <= 0):
        raise ValueError("Invalid sandbox memory/output/startup limits")
    if sc["executor"] == "mock" and b["kind"] != "mock":
        raise ValueError("Mock scoring is allowed only with the mock backend")
    if d["split"] not in {"train", "dev", "calibration", "test"}:
        raise ValueError("Unknown data split")
    if not g["budgets"] or g["budgets"] != sorted(set(g["budgets"])):
        raise ValueError("generation.budgets must be sorted and unique")
    integers = [*g["budgets"], g["batch_size"], g["length"], d["questions"],
                sc["workers"], a["bootstrap"],
                *cfg["benchmark"]["batch_sizes"], cfg["benchmark"]["repeats"]]
    if any(type(v) is not int or v < 1 for v in integers):
        raise ValueError("Counts, K, batch sizes and lengths must be positive integers")
    if any(type(s[k]) is not int or s[k] < 0 for k in ["est", "eval"]) or (
            s['protocol'] == 'stochastic' and s["est"] + s["eval"] == 0):
        raise ValueError("Rollout pools must be nonnegative with a positive total")
    if any(type(d[k]) is not int or d[k] < 0 for k in ["train_size", "dev_size", "calibration_size"]):
        raise ValueError("Invalid split sizes")
    if any(type(s[k]) is not int or s[k] < 0 for k in ["seed"]) or type(d["seed"]) is not int:
        raise ValueError("Explicit integer seeds required")
    if sc["timeout"] <= 0 or not a["budgets"] or any(v <= 0 for v in a["budgets"]):
        raise ValueError("Invalid timeout or cost caps")
    if type(a["seed"]) is not int or a["seed"] < 0 or d["seed"] < 0:
        raise ValueError("Invalid data/allocation seed")
    if g["precision"] not in {"upstream", "bf16"} or g["temperature"] <= 0 or not 0 < g["p_nucleus"] <= 1:
        raise ValueError("Invalid generation settings")
    if any(type(v) is not int or v < 1 for v in a["est_sizes"]):
        raise ValueError("Invalid est_sizes")
    if d["source"] in {"local", "prepared"} and not d["path"]:
        raise ValueError("Local/prepared data requires data.path")
    if cfg["benchmark"]["warmup"] < 0:
        raise ValueError("Invalid benchmark warmup")
    from .router.config import validate as validate_router
    validate_router(cfg["router"])
