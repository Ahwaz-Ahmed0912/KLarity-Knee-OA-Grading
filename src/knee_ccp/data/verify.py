"""Data audit: counts, corrupt files, exact + near duplicates, subject overlap. Writes reports/data_audit.md."""
from __future__ import annotations

import numpy as np
import pandas as pd

from knee_ccp.core.config import Config


def _popcount(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    return np.unpackbits(x.view(np.uint8).reshape(*x.shape, 8), axis=-1).sum(-1)


def near_duplicate_pairs(a: pd.DataFrame, b: pd.DataFrame, max_hamming: int, chunk: int = 512) -> pd.DataFrame:
    """All (a_i, b_j) with pHash Hamming distance <= max_hamming. a and b need 'key' and 'phash' columns."""
    ha = np.array([int(h, 16) for h in a["phash"]], dtype=np.uint64)
    hb = np.array([int(h, 16) for h in b["phash"]], dtype=np.uint64)
    out = []
    for i in range(0, len(ha), chunk):
        d = _popcount(ha[i:i + chunk, None] ^ hb[None, :])
        ii, jj = np.nonzero(d <= max_hamming)
        for x, y in zip(ii, jj):
            out.append((a["key"].iloc[i + x], b["key"].iloc[y], int(d[x, y])))
    return pd.DataFrame(out, columns=["key_a", "key_b", "hamming"])


def audit(cfg: Config, manifests: dict[str, pd.DataFrame]) -> str:
    thr = int(cfg.get("problem.near_duplicate.phash_max_hamming", 4))
    lines = ["# Data audit", ""]
    for ds, df in manifests.items():
        lines += [f"## {ds}", "", f"- files scanned: {len(df)}",
                  f"- unreadable: {int((~df['readable']).sum())}",
                  f"- unparsed (label/split): {int(df['parse_problem'].notna().sum())}"]
        if "variant" in df and df["variant"].notna().any():
            lines.append(f"- variants found: {sorted(df['variant'].dropna().unique())}; "
                         f"selected: {sorted(df.loc[df['variant_selected'], 'variant'].dropna().unique())}")
        if "k4_note" in df:
            lines.append(f"- K4 label policy: {df['k4_note'].iloc[0]}")
        if "excluded" in df:
            for reason, n in df["excluded"].fillna("").value_counts().items():
                if reason:
                    lines.append(f"- excluded ({reason}): {n}")
        keep = df["readable"] & df["variant_selected"] & df["label_final"].notna()
        if "excluded" in df:
            keep &= df["excluded"].fillna("").eq("")
        sel = df[keep]
        lines.append(f"- usable images: {len(sel)}")
        if len(sel):
            tab = pd.crosstab(sel["split"], sel["label_final"].astype(int), margins=True)
            lines += ["", "Images per split x KL grade:", "", tab.to_markdown(), ""]
            sizes = sel.groupby(["width", "height"]).size().sort_values(ascending=False).head(5)
            lines.append(f"- most common sizes (w, h): {dict(sizes)}")
            dup = sel[sel.duplicated("sha256", keep=False)]
            lines.append(f"- exact duplicate files (sha256): {len(dup)}")
            has_subj = sel["subject_id"].notna().mean()
            lines.append(f"- filenames carrying an OAI-style subject ID: {has_subj:.0%}")
            if ds == "K3" and has_subj > 0.5:
                used = sel if cfg.get("problem.k3.include_auto_test", False) else sel[sel["split"] != "auto_test"]
                g = used.dropna(subset=["subject_id"]).groupby("subject_id")["split"].nunique()
                lines.append(f"- participants in more than one of the splits used for modelling: {int((g > 1).sum())} "
                             f"of {len(g)}  <-- must be 0; else set k3.use_published_split: false")
                if "auto_test" in set(sel["split"]):
                    lines.append("- (auto_test re-crops the test knees and is excluded from modelling)")
        unparsed = df[df["parse_problem"].notna()]["rel_path"].head(10).tolist()
        if unparsed:
            lines += ["", "First unparsed paths (fix the parser, never guess labels):", *[f"- `{u}`" for u in unparsed]]
        lines.append("")
    if "K3" in manifests:
        k3 = manifests["K3"]
        k3 = k3[k3["readable"] & k3["variant_selected"] & k3["phash"].notna() & (k3["split"] != "auto_test")]
        tr = k3[k3["split"].isin(["train", "val"])]
        te = k3[k3["split"] == "test"]
        if len(tr) and len(te):
            nd = near_duplicate_pairs(te, tr, thr)
            lines += ["## Cross-split near duplicates", "",
                      f"- K3 test vs train/val pairs with pHash Hamming <= {thr}: {len(nd)} "
                      "(look-alike candidates; inspect a few -- the patient-ID check above is the hard test)"]
            nd.to_csv(cfg.path("manifests") / "near_duplicates_K3_test_vs_trainval.csv", index=False)
        if "K4" in manifests and len(tr):
            k4 = manifests["K4"]
            ok4 = k4["excluded"].fillna("").eq("") if "excluded" in k4 else True
            k4 = k4[k4["readable"] & k4["phash"].notna() & ok4]
            if len(k4):
                nd4 = near_duplicate_pairs(k4, k3, thr)
                lines.append(f"- K4 vs K3 pairs with pHash Hamming <= {thr}: {len(nd4)} "
                             "(should be ~0: K4 must be independent)")
                nd4.to_csv(cfg.path("manifests") / "near_duplicates_K4_vs_K3.csv", index=False)
    text = "\n".join(lines)
    out = cfg.root / "reports" / "data_audit.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return text
