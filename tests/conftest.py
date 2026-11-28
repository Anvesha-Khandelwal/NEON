"""Shared fixtures for the SENTINEL test-suite.

Run from the project root:   python -m pytest tests -v
"""
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim import Sim  # noqa: E402

DATA_DIR = ROOT / "data"
MAPS_DIR = ROOT / "maps"


def practice_map_names():
    if not MAPS_DIR.is_dir():
        return []
    return sorted(p.stem for p in MAPS_DIR.glob("*.json"))


def pytest_generate_tests(metafunc):
    """Any test taking a `map_name` argument runs once per practice map."""
    if "map_name" in metafunc.fixturenames:
        names = practice_map_names()
        metafunc.parametrize(
            "map_name",
            names or [pytest.param(None, marks=pytest.mark.skip(reason="no maps/*.json found"))],
        )


@pytest.fixture
def root():
    return ROOT


@pytest.fixture
def data_dir():
    if not (DATA_DIR / "intel_history.csv").exists():
        pytest.skip("data/intel_history.csv not found")
    return DATA_DIR


@pytest.fixture
def make_sim(tmp_path):
    """Build a Sim on a synthetic map:  make_sim(mines=[(3,3)], file=(2,5))."""

    def _make(mines, file, actions=100, map_dir=None):
        map_json = tmp_path / "synthetic.json"
        map_json.write_text(json.dumps({
            "mines": [list(m) for m in mines],
            "file": list(file),
            "actions": actions,
        }))
        md = map_dir or (tmp_path / "synthetic")
        os.makedirs(md, exist_ok=True)
        return Sim(str(map_json), str(md), str(DATA_DIR))

    return _make
