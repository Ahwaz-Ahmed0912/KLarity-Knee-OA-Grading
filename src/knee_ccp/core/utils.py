"""Seeding, timing, run logging and small I/O helpers."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import random
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


@contextmanager
def timer():
    t = {"start": time.perf_counter(), "seconds": None}
    try:
        yield t
    finally:
        t["seconds"] = time.perf_counter() - t["start"]


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def git_commit(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "no-git"


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _json_default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


RUN_FIELDS = ["run_id", "timestamp", "commit", "problem", "stage", "model", "variant", "fold",
              "split_checksum", "seed", "params", "metrics", "train_seconds", "infer_ms_per_sample",
              "n_params", "size_mb", "python", "host", "notes"]


def log_run(runs_csv: Path, **row: Any) -> str:
    """Append one experiment record to artifacts/runs.csv (the single source for every reported number)."""
    runs_csv.parent.mkdir(parents=True, exist_ok=True)
    row.setdefault("timestamp", datetime.now().isoformat(timespec="seconds"))
    row.setdefault("python", platform.python_version())
    row.setdefault("host", platform.node())
    row["run_id"] = row.get("run_id") or sha256_text(json.dumps(row, sort_keys=True, default=str))[:12]
    for k in ("params", "metrics"):
        if k in row and not isinstance(row[k], str):
            row[k] = json.dumps(row[k], default=_json_default)
    new = not runs_csv.exists()
    with open(runs_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RUN_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
    return row["run_id"]
