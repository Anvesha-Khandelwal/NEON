"""Full-mission tests: runs agent.run(sim) on practice maps and synthetic layouts.

Safety (never stepping on a mine, staying within budget) is asserted everywhere.
Extraction is asserted only where the file is actually reachable.
"""
import pytest

from conftest import MAPS_DIR, ROOT
from sim import Sim


def run_agent(sim, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)          # trace.log / models land in tmp dir
    import agent
    agent.run(sim)
    return sim.summary()


# ---------------- practice maps ----------------------------------------
def test_practice_map_extracts_alive(map_name, data_dir, tmp_path, monkeypatch):
    sim = Sim.practice(map_name, kit_dir=str(ROOT))
    s = run_agent(sim, tmp_path, monkeypatch)
    assert s["agent_alive"], f"agent died on {map_name}\n{sim.render()}"
    assert s["file_extracted"], f"file not extracted on {map_name}\n{sim.render()}"
    assert s["actions_used"] <= 100


def test_run_is_deterministic(data_dir, tmp_path, monkeypatch):
    names = sorted(p.stem for p in MAPS_DIR.glob("*.json"))
    if not names:
        pytest.skip("no practice maps")
    a = run_agent(Sim.practice(names[0], kit_dir=str(ROOT)), tmp_path, monkeypatch)
    b = run_agent(Sim.practice(names[0], kit_dir=str(ROOT)), tmp_path, monkeypatch)
    assert a == b


def test_trace_log_is_written(data_dir, tmp_path, monkeypatch):
    names = sorted(p.stem for p in MAPS_DIR.glob("*.json"))
    if not names:
        pytest.skip("no practice maps")
    run_agent(Sim.practice(names[0], kit_dir=str(ROOT)), tmp_path, monkeypatch)
    candidates = [tmp_path / "trace.log", ROOT / "trace.log"]
    assert any(p.exists() and p.stat().st_size > 0 for p in candidates)


# ---------------- synthetic "unseen" maps ------------------------------
# (mines, file, must_extract)
LAYOUTS = {
    "scattered":        ([(3, 3), (5, 2), (2, 6)],                 (6, 6), True),
    "far_corner":       ([(4, 4), (5, 5), (6, 6)],                 (8, 8), True),
    "file_near_start":  ([(5, 5), (6, 2), (7, 7), (3, 6)],         (1, 3), True),
    "five_mines":       ([(2, 4), (3, 2), (4, 6), (5, 3), (6, 5)], (7, 7), False),
    "walled_in":        ([(2, 2), (3, 1), (1, 3)],                 (4, 4), False),  # unreachable
    "file_boxed_by_mines": ([(3, 4), (4, 3), (4, 5), (5, 4)],      (4, 4), False),  # unreachable
}


@pytest.mark.parametrize("name", LAYOUTS)
def test_synthetic_layout(name, make_sim, data_dir, tmp_path, monkeypatch):
    mines, file_cell, must_extract = LAYOUTS[name]
    # reuse a practice map's intel files as (possibly misleading) pre-mission intel
    intel_dir = MAPS_DIR / "map_A"
    if not intel_dir.is_dir():
        pytest.skip("maps/map_A intel not found")
    sim = make_sim(mines, file_cell, map_dir=intel_dir)
    s = run_agent(sim, tmp_path, monkeypatch)
    assert s["agent_alive"], f"died on '{name}'\n{sim.render()}"
    assert s["actions_used"] <= 100
    if must_extract:
        assert s["file_extracted"], f"did not extract on '{name}'\n{sim.render()}"
