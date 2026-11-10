"""Utilitas bersama: seed dan determinisme (§10.4), pola ketersediaan (§13.3), JSON."""
import itertools
import json
import os
import random
from datetime import datetime
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.config import M  # noqa: E402

PATTERNS = [c for c in itertools.product([0, 1], repeat=M) if sum(c) > 0]   # 15 pola
FULL_PATTERN = (1,) * M


def pattern_str(c) -> str:
    return "".join(str(int(v)) for v in c)


def pattern_tensor(c, n: int, device) -> torch.Tensor:
    return torch.tensor(c, dtype=torch.float32, device=device).expand(n, M).clone()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast(device):
    """bf16 autocast di GPU; tidak melakukan apa-apa di CPU."""
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.device(device).type == "cuda")


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def save_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return o.as_posix()
    return str(o)
