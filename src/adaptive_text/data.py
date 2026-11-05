"""Immutable question-level partitions; gold-free generation views."""

import json
from pathlib import Path
import random
import re
import unicodedata
from collections import Counter

from .io import atomic_json, atomic_jsonl, file_hash, fingerprint, read_json, read_jsonl


def normalize(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip().casefold()


def canonical(rows, source):
    result = []
    for i, row in enumerate(rows):
        question = row.get("question", row.get("prompt"))
        gold = row.get("gold_answer", row.get("answer", row.get("response_ground_truth")))
        if not isinstance(question, str) or not question.strip() or not isinstance(gold, (str, int, float)):
            raise ValueError(f"Invalid question/gold in {source} row {i}")
        h = fingerprint(normalize(question))
        result.append({"example_id": h, "question": question.strip(), "gold_answer": str(gold),
                       "question_hash": h, "provenance": {"source": source, "row": i,
                       "original_id": str(row.get("id", row.get("example_id", i)))}})
    return result


def local_rows(path):
    path = Path(path)
    if path.suffix == ".jsonl":
        return read_jsonl(path)
    value = json.loads(path.read_text())
    if not isinstance(value, list):
        raise ValueError("Local JSON must be a list of examples")
    return value


def prepare(cfg, output):
    if cfg['data']['source'] == 'prepared':
        from .mdlm_data import prepare_frozen
        return prepare_frozen(cfg, output)
    output = Path(output)
    root = output / "data"
    d = cfg["data"]
    settings = {k: v for k, v in d.items() if k not in {"questions", "split"}}
    if d["source"] == "mock":
        n = d["train_size"] + d["dev_size"] + d["calibration_size"] + 32
        train = [{"question": f"Compute {i + 1} + {i % 17 + 2}.",
                  "answer": str(i + 1 + i % 17 + 2)} for i in range(n)]
        test = []
        provenance = {"kind": "synthetic mock arithmetic; not a scientific result"}
    elif d["source"] == "local":
        train = local_rows(d["path"])
        test = local_rows(d["test_path"]) if d["test_path"] else []
        provenance = {"train_sha256": file_hash(d["path"]),
                      "test_sha256": file_hash(d["test_path"]) if d["test_path"] else None}
    else:
        from datasets import load_dataset
        dataset = load_dataset(d["dataset"], "main", revision=d["revision"])
        train, test = list(dataset["train"]), list(dataset["test"])
        provenance = {"dataset": d["dataset"], "revision": d["revision"],
                      "fingerprints": {k: v._fingerprint for k, v in dataset.items()}}
    train, test = canonical(train, "train-source"), canonical(test, "official-test")
    hashes = [r["question_hash"] for r in train + test]
    duplicates = sorted(h for h, count in Counter(hashes).items() if count > 1)
    report = {"duplicates": duplicates, "provenance": provenance,
              "note": "Exact normalized duplicates only; base-model training overlap is NOT certified."}
    if duplicates:
        atomic_json(output / "duplicate_report.json", report)
        raise ValueError("Duplicate questions detected; see duplicate_report.json")
    random.Random(d["seed"]).shuffle(train)
    needed = sum(d[k] for k in ["dev_size", "calibration_size", "train_size"])
    if len(train) < needed:
        raise ValueError(f"Need {needed} source questions, found {len(train)}; configure split sizes")
    parts, start = {}, 0
    for name in ["dev", "calibration", "train"]:
        stop = start + d[f"{name}_size"]
        parts[name], start = train[start:stop], stop
    parts["unused"], parts["test"] = train[start:], test
    for name, rows in parts.items():
        for row in rows:
            row["split"] = name
    manifest = {"settings": settings, "provenance": provenance,
                "split_hashes": {name: fingerprint(rows) for name, rows in parts.items()},
                "counts": {name: len(rows) for name, rows in parts.items()}}
    existing = root / "manifest.json"
    if existing.exists() and read_json(existing) != manifest:
        raise ValueError("Data manifest changed; use a new output directory")
    for name, rows in parts.items():
        path = root / f"{name}.jsonl"
        if path.exists() and read_jsonl(path) != rows:
            raise ValueError(f"Corrupt or incompatible data split: {path}")
        atomic_jsonl(path, rows)
    atomic_json(existing, manifest)
    atomic_json(root / "overlap_report.json", report)
    return manifest


def selected(cfg, output):
    root = Path(output) / "data"
    if not (root / "manifest.json").exists():
        prepare(cfg, output)
    manifest = read_json(root / "manifest.json")
    settings = {k: v for k, v in cfg["data"].items() if k not in {"questions", "split"}}
    if settings != manifest["settings"]:
        raise ValueError("Data settings differ from the prepared manifest")
    name = cfg["data"]["split"]
    rows = read_jsonl(root / f"{name}.jsonl")
    if fingerprint(rows) != manifest["split_hashes"][name]:
        raise ValueError("Data split hash mismatch")
    if len(rows) < cfg["data"]["questions"]:
        raise ValueError(f"Only {len(rows)} questions in split {name}")
    return rows[:cfg["data"]["questions"]], manifest


def generation_view(rows):
    return [{"example_id": r["example_id"], "question": r["question"]} for r in rows]
