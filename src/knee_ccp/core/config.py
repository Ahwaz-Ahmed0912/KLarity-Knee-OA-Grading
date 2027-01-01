"""Load project + problem configs and resolve paths relative to the project root."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[3]  # .../Project


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@dataclass
class Config:
    root: Path
    project: dict
    problem: dict
    classical: dict
    neural: dict

    def path(self, key: str) -> Path:
        p = self.root / self.project["paths"][key]
        p.mkdir(parents=True, exist_ok=True) if not p.suffix else p.parent.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def seed(self) -> int:
        return int(self.project.get("seed", 42))

    @property
    def code(self) -> str:
        return self.problem["code"]

    @property
    def n_classes(self) -> int:
        return len(self.problem["labels"]["classes"])

    @property
    def class_names(self) -> list[str]:
        return list(self.problem["labels"]["names"])

    def get(self, dotted: str, default: Any = None) -> Any:
        cur: Any = {"project": self.project, "problem": self.problem}
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur


def load_config(problem: str | None = None, root: Path | None = None) -> Config:
    root = Path(root) if root else ROOT
    project = load_yaml(root / "configs" / "project.yaml")
    code = problem or project["problem"]
    prob = load_yaml(root / "configs" / "problems" / f"{code}.yaml")
    if "inherits" in prob:  # e.g. P2 inherits data/labels/split from P1
        parent = load_yaml(root / "configs" / "problems" / f"{prob['inherits']}.yaml")
        prob = _deep_merge(parent, prob)
    classical = load_yaml(root / "configs" / "models" / "classical.yaml")
    neural = load_yaml(root / "configs" / "models" / "neural.yaml")
    return Config(root=root, project=project, problem=prob, classical=classical, neural=neural)
