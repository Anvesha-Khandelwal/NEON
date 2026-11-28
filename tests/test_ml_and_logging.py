"""Tests for ml_model.py and trace_logger.py (need data/ and maps/ from the kit)."""
import os

import pandas as pd
import pytest

from conftest import MAPS_DIR
from ml_model import get_trained_models, TargetEstimator
from trace_logger import TraceLogger


@pytest.fixture
def models(data_dir, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)          # keep models/ and reports/ out of the repo
    return get_trained_models(str(data_dir))


def _map_files(name="map_A"):
    d = MAPS_DIR / name
    files = {k: d / k for k in ("intel_live.csv", "sigint_pings.csv", "listening_posts.csv")}
    if not all(p.exists() for p in files.values()):
        pytest.skip(f"maps/{name} intel files not found")
    return files


def test_models_expose_metrics(models):
    clf, sig = models
    assert isinstance(clf.metrics, dict) and isinstance(sig.metrics, dict)


def test_intel_classifier_beats_chance(models):
    clf, _ = models
    assert clf.metrics.get("accuracy", 0) > 0.55


def test_credibility_probabilities_valid(models):
    clf, _ = models
    df = pd.read_csv(_map_files()["intel_live.csv"])
    probs = clf.predict_credibility(df)
    assert len(probs) == len(df)
    assert all(0.0 <= float(p) <= 1.0 for p in probs)


def test_target_estimate_is_on_grid(models):
    clf, sig = models
    f = _map_files()
    cell, scores = TargetEstimator(clf, sig).estimate_file_location(
        str(f["listening_posts.csv"]), str(f["sigint_pings.csv"]), str(f["intel_live.csv"]))
    assert 1 <= cell[0] <= 8 and 1 <= cell[1] <= 8
    assert isinstance(scores, dict)


def test_target_estimate_with_missing_intel_does_not_crash(models):
    clf, sig = models
    result = TargetEstimator(clf, sig).estimate_file_location(None, None, None)
    assert len(result) == 2


def test_trace_logger_writes_output(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    logger = TraceLogger()
    logger.log_ml_summary({"Target File Estimate": "(3, 3)"})
    percept = {"pos": (1, 1), "tremor": False, "signal": "NONE", "last_result": "START",
               "agent_alive": True, "has_file": False, "actions_left": 100, "mission_over": False}
    logger.log_step(percept=percept, inferences=["test"], action=("MOVE", "N"),
                    justification="unit test", result=dict(percept, pos=(2, 1)),
                    grid_snapshot="grid")
    logger.log_mission_outcome(True, 5, "unit test")
    logs = [p for p in tmp_path.rglob("*") if p.is_file() and p.suffix in (".log", ".txt", ".md")]
    assert logs and any(p.stat().st_size > 0 for p in logs)
