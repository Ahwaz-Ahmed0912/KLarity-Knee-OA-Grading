"""Tests run on a temporary copy of the project with SYNTHETIC images (never real data, never results)."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="session")
def synth_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("proj")
    shutil.copytree(ROOT / "configs", root / "configs")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_synthetic.py"), "--root", str(root), "--n", "12"],
                   check=True)
    from knee_ccp.run import main
    main(["--stage", "data", "--problem", "P2", "--root", str(root)])
    return root


@pytest.fixture(scope="session")
def cfg(synth_root):
    from knee_ccp.core.config import load_config
    return load_config("P2", synth_root)
