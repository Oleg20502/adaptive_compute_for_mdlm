"""Explicit first-study choices, separate from frozen DLM generation settings."""
import math

DEFAULTS = {
    "questions": 2048, "rollouts": 64, "train_sizes": [512, 1024, 2048],
    "sample_sizes": [8, 16, 32, 64], "dev_est": 256, "dev_eval": 128,
    "encoders": ["e5", "dlm"], "heads": ["linear", "mlp"],
    "seeds": [7101, 7102, 7103], "bootstrap": 5000, "bootstrap_seed": 9143,
    "budgets": list(range(32, 129, 4)), "primary_budgets": [48, 64, 80],
    "device": "cuda", "python": None, "feature_batch_size": 64,
    "e5_model": "intfloat/e5-small-v2",
    "e5_revision": "ffb93f3bd4047442299a41ebb6fa998a38507c52",
    "epochs": 200, "patience": 20, "min_delta": 1e-5, "batch_size": 128,
    "learning_rate": 1e-3, "weight_decay": 1e-3, "hidden_size": 128, "dropout": .1,
    "gain_alphas": [1., 10.], "difficulty_folds": 5,
    "tfidf_max_features": 50000, "tfidf_min_df": 2,
    "runtime_seed": 7101, "benchmark": True, "benchmark_repeats": 3,
    "trajectory_epochs": [25, 50, 100, 200, 400, 800, 1200, 1600, 2000],
    "regularization_weight_decays": [0., .001, .01, .1, 1.],
    "regularization_folds": 4,
    "gain_reference": None,
    "gain_ridge_lambdas": [0., 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, .1],
    "loss_eval_root": None,
    "loss_new_features": None,
    "loss_mixed_alphas": [1.,10.],
    "benchmark_warmup": 1, "benchmark_questions": 512, "policy": None, "input": None,
}


def validate(r):
    alphas=r['loss_mixed_alphas']
    if (not alphas or any(type(x) not in {int,float} or not math.isfinite(x) or x<=0 for x in alphas)
            or len(set(alphas))!=len(alphas)):
        raise ValueError('Mixed loss alphas must be unique finite positive numbers')
    ridge=r['gain_ridge_lambdas']
    if (not ridge or any(type(x) not in {int,float} or not math.isfinite(x) or x<0 for x in ridge)
            or len(set(ridge))!=len(ridge)):
        raise ValueError('Gain ridge lambdas must be unique finite nonnegative numbers')
    decays=r['regularization_weight_decays']
    if (not decays or any(type(x) not in {int,float} or not math.isfinite(x) or x<0 for x in decays)
            or len(set(decays))!=len(decays)):
        raise ValueError('Regularization weight decays must be unique finite nonnegative numbers')
    if type(r['regularization_folds']) is not int or r['regularization_folds']<2:
        raise ValueError('Regularization requires at least two question folds')
    epochs=r['trajectory_epochs']
    if not epochs or any(type(x) is not int or x<1 for x in epochs) or epochs!=sorted(set(epochs)):
        raise ValueError('Trajectory epochs must be sorted unique positive integers')
    counts = [r[k] for k in ["questions", "rollouts", "dev_est", "dev_eval", "bootstrap",
              "feature_batch_size", "epochs", "patience", "batch_size", "hidden_size",
              "difficulty_folds", "tfidf_max_features", "tfidf_min_df", "benchmark_repeats", "benchmark_questions"]]
    counts += r["train_sizes"] + r["sample_sizes"]
    if any(type(x) is not int or x < 1 for x in counts):
        raise ValueError("Router counts must be positive integers")
    if not r["train_sizes"] or not r["sample_sizes"] or max(r["train_sizes"]) > r["questions"] or max(r["sample_sizes"]) > r["rollouts"]:
        raise ValueError("Router learning curves exceed the collected table")
    if r["questions"] not in r["train_sizes"] or r["rollouts"] not in r["sample_sizes"]:
        raise ValueError("Router full N/S must be included in learning curves")
    if not r["encoders"] or set(r["encoders"]) - {"e5", "dlm", "mock"}:
        raise ValueError("Unknown router encoder")
    if not r["heads"] or set(r["heads"]) - {"linear", "mlp"}:
        raise ValueError("Unknown router head")
    if not r["seeds"] or any(type(s) is not int or s < 0 for s in r["seeds"]):
        raise ValueError("Explicit router seeds required")
    if r["runtime_seed"] not in r["seeds"]:
        raise ValueError("runtime_seed must be one of the training seeds")
    if r["device"] not in {"cpu", "cuda"} or type(r["benchmark"]) is not bool:
        raise ValueError("Invalid router device/benchmark setting")
    if (not r["budgets"] or not r["primary_budgets"] or
            not set(r["primary_budgets"]).issubset(r["budgets"])):
        raise ValueError("Primary budgets must occur in router budgets")
    numbers = [r[k] for k in ["learning_rate", "weight_decay", "min_delta", "dropout"]]
    numbers += r["budgets"] + r["gain_alphas"]
    if any(not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0 for x in numbers):
        raise ValueError("Invalid router numerical setting")
    if r["learning_rate"] <= 0 or not 0 <= r["dropout"] < 1 or r["difficulty_folds"] < 2:
        raise ValueError("Invalid router optimizer/folds")
    if r['questions']<2:
        raise ValueError('Difficulty cross-fitting requires at least two training questions')
    if (r['budgets']!=sorted(set(r['budgets'])) or any(x<=0 for x in r['budgets'])
            or any(type(r[k]) is not int or r[k]<0 for k in ['bootstrap_seed','benchmark_warmup'])):
        raise ValueError('Invalid router budgets/seed/warmup')
