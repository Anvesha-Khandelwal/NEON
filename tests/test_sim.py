"""Sanity tests for the organiser's simulator + validity of the practice maps.
These only depend on sim.py, so they should always pass."""
import json

from conftest import MAPS_DIR
from sim import MP, SIZE, manhattan, neighbours


# ---------- helpers ----------------------------------------------------
def test_manhattan_and_neighbours():
    assert manhattan((1, 1), (3, 4)) == 5
    assert set(neighbours((1, 1))) == {(2, 1), (1, 2)}          # corner
    assert len(neighbours((4, 4))) == 4                         # interior
    assert all(1 <= r <= SIZE and 1 <= c <= SIZE for r, c in neighbours((8, 8)))


# ---------- movement ---------------------------------------------------
def test_reset_percept(make_sim):
    p = make_sim([(5, 5)], (3, 3)).reset()
    assert p["pos"] == MP and p["last_result"] == "START"
    assert p["actions_left"] == 100 and p["agent_alive"] and not p["has_file"]
    assert not p["mission_over"]


def test_move_north_and_east(make_sim):
    sim = make_sim([(5, 5)], (3, 3)); sim.reset()
    assert sim.step(("MOVE", "N"))["pos"] == (2, 1)
    assert sim.step(("MOVE", "E"))["pos"] == (2, 2)


def test_blocked_off_grid_still_costs_action(make_sim):
    sim = make_sim([(5, 5)], (3, 3)); sim.reset()
    p = sim.step(("MOVE", "S"))
    assert p["last_result"] == "BLOCKED" and p["pos"] == MP
    assert p["actions_left"] == 99


def test_bad_action_and_string_actions(make_sim):
    sim = make_sim([(5, 5)], (3, 3)); sim.reset()
    assert sim.step(("JUMP",))["last_result"] == "BAD_ACTION"
    assert sim.step("MOVE N")["pos"] == (2, 1)
    assert sim.step("E")["pos"] == (2, 2)


# ---------- sensors ----------------------------------------------------
def test_tremor(make_sim):
    sim = make_sim([(3, 1)], (8, 8)); sim.reset()
    assert sim.step(("MOVE", "N"))["tremor"] is True            # (2,1) touches (3,1)
    assert sim.step(("MOVE", "S"))["tremor"] is False           # (1,1) does not


def test_signal_levels(make_sim):
    sim = make_sim([(8, 8)], (1, 4)); p = sim.reset()
    assert p["signal"] == "NONE"                                # distance 3
    assert sim.step(("MOVE", "E"))["signal"] == "WEAK"          # distance 2
    assert sim.step(("MOVE", "E"))["signal"] == "STRONG"        # distance 1
    p = sim.step(("MOVE", "E"))
    assert p["last_result"] == "FOUND_FILE" and p["has_file"]
    assert p["signal"] == "NONE"                                # file already held


# ---------- mines ------------------------------------------------------
def test_stepping_on_mine_ends_mission(make_sim):
    sim = make_sim([(2, 2)], (8, 8)); sim.reset()
    sim.step(("MOVE", "E"))
    p = sim.step(("MOVE", "N"))
    assert p["last_result"] == "MINE" and not p["agent_alive"] and p["mission_over"]
    assert sim.step(("MOVE", "N"))["last_result"] == "MISSION_OVER"
    assert sim.summary()["agent_alive"] is False


# ---------- extraction -------------------------------------------------
def test_extract_refusals(make_sim):
    sim = make_sim([(8, 8)], (1, 3)); sim.reset()
    assert sim.step(("EXTRACT",))["last_result"] == "NO_FILE"
    sim.step(("MOVE", "E"))
    assert sim.step(("EXTRACT",))["last_result"] == "NOT_AT_MP"


def test_full_successful_mission(make_sim):
    sim = make_sim([(8, 8)], (1, 3)); sim.reset()
    for a in ["E", "E", "W", "W"]:
        sim.step(("MOVE", a))
    p = sim.step(("EXTRACT",))
    assert p["last_result"] == "EXTRACTED" and p["mission_over"]
    s = sim.summary()
    assert s["file_extracted"] and s["agent_alive"] and s["actions_used"] == 5


def test_budget_exhaustion(make_sim):
    sim = make_sim([(8, 8)], (5, 5), actions=3); sim.reset()
    for _ in range(3):
        p = sim.step(("MOVE", "S"))
    assert p["mission_over"] and p["actions_left"] == 0
    assert not sim.summary()["file_extracted"]


# ---------- practice-map validity (runs once per maps/*.json) ----------
def test_practice_map_is_valid(map_name):
    m = json.loads((MAPS_DIR / f"{map_name}.json").read_text())
    mines = {tuple(x) for x in m["mines"]}
    file_cell = tuple(m["file"])
    assert 3 <= len(mines) <= 5
    assert file_cell not in mines
    assert not ({MP, (1, 2), (2, 1)} & mines)
    assert all(1 <= r <= SIZE and 1 <= c <= SIZE for r, c in mines | {file_cell})
    for name in ("intel_live.csv", "sigint_pings.csv", "listening_posts.csv"):
        assert (MAPS_DIR / map_name / name).exists(), f"missing {name}"
