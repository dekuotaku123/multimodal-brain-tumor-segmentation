import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def deep_merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path, overrides=None):
    base = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text())
    exp = yaml.safe_load(Path(path).read_text())
    cfg = deep_merge(base, exp)
    for ov in overrides or []:  # "train.epochs=2"
        key, val = ov.split("=", 1)
        d = cfg
        *parents, last = key.split(".")
        for p in parents:
            d = d.setdefault(p, {})
        d[last] = yaml.safe_load(val)
    return cfg
