"""Unit tests for knowledge_base.py, inference.py and navigation.py.

They use only the calls visible in agent.py:
    kb.tell("VISIT", pos, tremor, signal, last_result, actions_left, has_file)
    kb.tell("SUSPECTED_MINE", cell, prob) / kb.tell("FILE_PREDICTION", cell)
    kb.ask("PROVEN_MINES" | "HAS_FILE" | "FILE_CANDIDATES" | "FILE_TARGET")
    kb.visited / kb.proven_safe / kb.proven_mines / kb.suspected_mines
    InferenceEngine(kb).infer()  -> int (number of new deductions)
    Navigator(kb).decide_next_action(pos) -> action tuple
If a test fails because of a differently-named attribute, adjust the test.
"""
import pytest

from knowledge_base import KnowledgeBase, MP, SIZE
from inference import InferenceEngine
from navigation import Navigator

DELTA = {"N": (1, 0), "S": (-1, 0), "E": (0, 1), "W": (0, -1)}


def visit(kb, pos, tremor=False, signal="NONE", result="OK", left=100, has_file=False):
    kb.tell("VISIT", pos, tremor, signal, result, left, has_file)


def apply(pos, action):
    dr, dc = DELTA[action[1]]
    return (pos[0] + dr, pos[1] + dc)


@pytest.fixture
def kb():
    return KnowledgeBase()


@pytest.fixture
def corridor_kb():
    """(1,1) calm, (1,2) calm, (2,1) tremor  =>  the only unknown neighbour
    of (2,1) is (3,1), so (3,1) must be a mine."""
    kb = KnowledgeBase()
    visit(kb, (1, 1))
    visit(kb, (1, 2))
    visit(kb, (2, 1), tremor=True)
    InferenceEngine(kb).infer()
    return kb


# ------------------------- knowledge base ------------------------------
def test_kb_constants():
    assert MP == (1, 1) and SIZE == 8


def test_kb_records_visit(kb):
    visit(kb, (1, 1))
    assert (1, 1) in kb.visited
    assert not kb.ask("HAS_FILE")


def test_kb_tracks_has_file(kb):
    visit(kb, (1, 1))
    visit(kb, (1, 2), signal="NONE", result="FOUND_FILE", has_file=True)
    assert kb.ask("HAS_FILE")


def test_kb_suspected_mine_is_not_proven(kb):
    kb.tell("SUSPECTED_MINE", (4, 4), 0.85)
    assert (4, 4) in kb.suspected_mines
    assert (4, 4) not in kb.proven_mines


def test_kb_file_prediction_is_a_grid_cell(kb):
    kb.tell("FILE_PREDICTION", (5, 6))
    target = kb.ask("FILE_TARGET")
    assert target is not None and len(target) == 2
    assert 1 <= target[0] <= SIZE and 1 <= target[1] <= SIZE


# ------------------------- inference -----------------------------------
def test_no_tremor_makes_neighbours_safe(kb):
    visit(kb, (1, 1))
    InferenceEngine(kb).infer()
    assert {(1, 2), (2, 1)} <= set(kb.proven_safe) | set(kb.visited)


def test_tremor_elimination_finds_mine(corridor_kb):
    assert (3, 1) in corridor_kb.ask("PROVEN_MINES")


def test_inference_reaches_fixpoint(corridor_kb):
    assert InferenceEngine(corridor_kb).infer() == 0


def test_visited_cells_are_never_mines(corridor_kb):
    assert not (set(corridor_kb.visited) & set(corridor_kb.ask("PROVEN_MINES")))


def test_proven_safe_and_mines_are_disjoint(corridor_kb):
    assert not (set(corridor_kb.proven_safe) & set(corridor_kb.proven_mines))


def test_ambiguous_tremor_proves_nothing(kb):
    """(2,2) tremor with several unknown neighbours must NOT prove a mine."""
    visit(kb, (1, 1)); visit(kb, (1, 2)); visit(kb, (2, 1))
    visit(kb, (2, 2), tremor=True)
    InferenceEngine(kb).infer()
    assert not kb.ask("PROVEN_MINES")


# ------------------------- navigation ----------------------------------
def test_action_is_valid(corridor_kb):
    action = Navigator(corridor_kb).decide_next_action((2, 1))
    assert action[0] in ("MOVE", "EXTRACT")
    if action[0] == "MOVE":
        assert action[1] in DELTA


def test_never_steps_onto_proven_mine(corridor_kb):
    nav = Navigator(corridor_kb)
    for pos in [(1, 1), (1, 2), (2, 1)]:
        action = nav.decide_next_action(pos)
        if action[0] == "MOVE":
            assert apply(pos, action) not in corridor_kb.ask("PROVEN_MINES")


def test_extracts_at_mp_with_file(kb):
    visit(kb, (1, 1), result="FOUND_FILE", has_file=True)
    InferenceEngine(kb).infer()
    assert Navigator(kb).decide_next_action((1, 1)) == ("EXTRACT",)


def test_returns_toward_mp_with_file(kb):
    visit(kb, (1, 1))
    visit(kb, (1, 2), result="FOUND_FILE", has_file=True)
    InferenceEngine(kb).infer()
    assert Navigator(kb).decide_next_action((1, 2)) == ("MOVE", "W")
