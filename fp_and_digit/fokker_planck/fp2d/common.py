import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np


def seed_for(seed, *namespace):
    raw = json.dumps([int(seed), *namespace], sort_keys=True).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little") % (2**63 - 1)


def rng_for(seed, *namespace):
    return np.random.default_rng(seed_for(seed, *namespace))


def key(a):
    return f"a_{float(a):.12g}"


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return jsonable(obj.item())
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(jsonable(value), indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def append_json(path, value):
    with Path(path).open("a") as f:
        f.write(json.dumps(jsonable(value), allow_nan=False) + "\n")


def sync_device(device):
    import torch
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


class Timer:
    def __init__(self, device="cpu"):
        self.device = device

    def __enter__(self):
        sync_device(self.device)
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        sync_device(self.device)
        self.seconds = time.perf_counter() - self.start
