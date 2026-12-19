"""Patient-level train/val/test split (no slice of a patient crosses splits)."""
from __future__ import annotations

import json
import random
from pathlib import Path


def patient_split(case_ids, ratios=(0.7, 0.15, 0.15), seed=42):
    ids = sorted(set(case_ids))
    if len(ids) != len(list(case_ids)):
        raise ValueError("Duplicate case ids")
    rng = random.Random(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_tr = int(round(ratios[0] * n))
    n_va = int(round(ratios[1] * n))
    split = {
        "train": sorted(ids[:n_tr]),
        "val": sorted(ids[n_tr:n_tr + n_va]),
        "test": sorted(ids[n_tr + n_va:]),
        "seed": seed,
        "ratios": list(ratios),
    }
    assert_disjoint(split)
    return split


def assert_disjoint(split):
    tr, va, te = set(split["train"]), set(split["val"]), set(split["test"])
    if tr & va or tr & te or va & te:
        raise AssertionError("Patient leakage between splits")


def save_split(split, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(split, indent=2))


def load_split(path):
    split = json.loads(Path(path).read_text())
    assert_disjoint(split)
    return split
