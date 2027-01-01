import json

import numpy as np
import pytest

from knee_ccp.data.manifest import load_manifest
from knee_ccp.data.splits import check_no_overlap, load_splits, make_splits


def test_no_subject_overlap(cfg):
    split = load_splits(cfg)
    check_no_overlap(split, load_manifest(cfg, "K3"))
    assert split["grouped_by_subject"]


def test_split_reproducible(cfg):
    before = load_splits(cfg)["checksum"]
    assert make_splits(cfg)["checksum"] == before


def test_tampered_split_is_rejected(cfg, tmp_path):
    p = cfg.path("splits") / f"{cfg.code}.json"
    original = p.read_text()
    data = json.loads(original)
    data["test"].append(data["train"][0])
    p.write_text(json.dumps(data))
    try:
        with pytest.raises(RuntimeError):
            load_splits(cfg)
    finally:
        p.write_text(original)


def test_k4_agreement_policy(cfg):
    k4 = load_manifest(cfg, "K4")
    assert k4["k4_note"].iloc[0].startswith("agreement")
    assert len(k4) > 0


def test_outer_folds_cover_pool(cfg):
    s = load_splits(cfg)
    assert set(s["outer_folds"]) == set(s["train"]) | set(s["val"])
    assert len(set(s["outer_folds"].values())) == cfg.get("project.cv.outer_folds")


def test_label_fractions_are_subsets(cfg):
    from knee_ccp.core.utils import read_json
    fr = read_json(cfg.path("splits") / f"{cfg.code}_label_fractions.json")
    pool = set(load_splits(cfg)["outer_folds"])
    sizes = {k: len(v) for k, v in fr.items()}
    assert all(set(v) <= pool for v in fr.values())
    assert sizes["0.05_r0"] < sizes["0.25_r0"] < sizes["1.00_r0"]
    assert np.isclose(sizes["1.00_r0"], len(pool))
