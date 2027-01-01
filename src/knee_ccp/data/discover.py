"""Find images in data/raw/K3 and data/raw/K4 (extracting nested zips safely) and parse labels from paths.

The two Mendeley releases are downloaded by hand, so this module is deliberately tolerant about layout:
  K3 (Chen): .../<variant e.g. kneeKL224>/<train|val|test|auto_test>/<0..4>/<file>.png
  K4 (Gornale): .../<MedicalExpert-I|MedicalExpert-II>/<0Normal|1Doubtful|...>/<file>
Anything it cannot parse is reported (never guessed) by `knee-ccp verify`.
"""
from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
K3_SPLITS = {"train", "val", "test", "auto_test"}
GRADE_WORDS = {"normal": 0, "doubtful": 1, "mild": 2, "moderate": 3, "severe": 4}
SUBJECT_RE = re.compile(r"(?<!\d)(9\d{6})(?!\d)")  # OAI participant IDs are 7 digits starting with 9
SIDE_RE = re.compile(r"(?<=\d)([LR])(?![a-z])|_(L|R)\b", re.IGNORECASE)


def _safe_extract(zf: zipfile.ZipFile, dest: Path) -> None:
    dest = dest.resolve()
    for m in zf.infolist():
        target = (dest / m.filename).resolve()
        if not str(target).startswith(str(dest)):  # zip-slip guard
            raise ValueError(f"Unsafe path in archive: {m.filename}")
    zf.extractall(dest)


def extract_archives(src: Path, dest: Path, max_depth: int = 3) -> list[Path]:
    """Extract every .zip under src into dest/<zip stem>/ (and zips inside those). Idempotent."""
    extracted: list[Path] = []
    frontier = [src]
    for _ in range(max_depth):
        new: list[Path] = []
        for root in frontier:
            for z in sorted(root.rglob("*.zip")):
                out = dest / z.stem if root == src else z.parent / z.stem
                if out.exists() and any(out.iterdir()):
                    continue
                out.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(z) as zf:
                    _safe_extract(zf, out)
                extracted.append(z)
                new.append(out)
        if not new:
            break
        frontier = new
    return extracted


def iter_images(*roots: Path):
    for root in roots:
        if root.exists():
            for p in sorted(root.rglob("*")):
                if p.suffix.lower() in IMG_EXT and not p.name.startswith("._") and "__MACOSX" not in p.parts:
                    yield p


def _grade_from_folder(name: str) -> int | None:
    s = name.strip().lower()
    m = re.match(r"^(?:kl[-_ ]?)?([0-4])(?:\D|$)", s)
    if m:
        return int(m.group(1))
    for word, g in GRADE_WORDS.items():
        if word in s:
            return g
    return None


def _subject_and_side(stem: str) -> tuple[str | None, str | None]:
    m = SUBJECT_RE.search(stem)
    subj = m.group(1) if m else None
    s = SIDE_RE.search(stem)
    side = (s.group(1) or s.group(2)).upper() if s else None
    return subj, side


@dataclass
class Parsed:
    path: Path
    label: int | None
    split: str | None
    variant: str | None
    expert: str | None
    subject_id: str | None
    side: str | None
    problem: str | None = None  # why it could not be parsed


def parse_k3(path: Path, base: Path) -> Parsed:
    parts = [p.lower() for p in path.relative_to(base).parts]
    split = next((p for p in reversed(parts[:-1]) if p in K3_SPLITS), None)
    label = _grade_from_folder(path.parent.name)
    variant = None
    if split:
        idx = len(parts) - 1 - parts[::-1].index(split)
        variant = "/".join(path.relative_to(base).parts[:idx]) or "root"
    subj, side = _subject_and_side(path.stem)
    prob = None if (split is not None and label is not None) else "unparsed split/label"
    return Parsed(path, label, split, variant, None, subj, side, prob)


def parse_k4(path: Path, base: Path) -> Parsed:
    rel = path.relative_to(base)
    label = _grade_from_folder(path.parent.name)
    expert = None
    for part in rel.parts[:-1]:
        low = part.lower().replace(" ", "")
        if "expert" in low:
            m = re.search(r"expert[-_]?(ii|2)\b", low) or re.search(r"(ii|2)$", low)
            expert = "expert2" if m else "expert1"
    subj, side = _subject_and_side(path.stem)
    prob = None if label is not None else "unparsed label"
    return Parsed(path, label, "external", None, expert, subj, side, prob)
