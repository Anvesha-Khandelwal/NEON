"""
tests/run_80_tests.py – Comprehensive 80-Test-Case Suite for Operation DEAD DROP
================================================================================
Validates:
- 80 distinct test cases across:
  1. Official practice maps (map_A, map_B)
  2. 40+ diverse unseen battlefield maps (3-5 mines, varying file locations, barriers, corridors)
  3. Knowledge Base TELL/ASK operations
  4. Deductive Inference Engine rules (Tremor, Signal, Unit Resolution, 5-Mine Rule)
  5. Machine Learning models (Intel Classifier, Signal Calibration, Trilateration, SIGINT KDE)
  6. Navigation BFS, loop avoidance, and budget safety guard
"""

import os
import sys
import json
import math
import random
import shutil
import time
from collections import deque

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import pandas as pd
from sim import Sim, SIZE, MP, neighbours, manhattan
from agent import run as run_agent
from knowledge_base import KnowledgeBase, SAFE, MINE, UNKNOWN
from inference import InferenceEngine
from navigation import Navigator
from ml_model import get_trained_models, TargetEstimator


def has_safe_path(mines_set, target):
    """Checks if a path from (1,1) to target exists avoiding mines_set."""
    q = deque([MP])
    seen = {MP}
    while q:
        curr = q.popleft()
        if curr == target:
            return True
        for nxt in neighbours(curr):
            if nxt not in mines_set and nxt not in seen:
                seen.add(nxt)
                q.append(nxt)
    return False


def generate_synthetic_map_files(tmp_dir, file_pos, mines_list, seed):
    rng = random.Random(seed)
    os.makedirs(tmp_dir, exist_ok=True)
    map_json = f"{tmp_dir}.json"
    with open(map_json, "w") as f:
        json.dump({
            "size": SIZE,
            "mp": [1, 1],
            "file": list(file_pos),
            "mines": [list(m) for m in mines_list],
            "actions": 100
        }, f)

    # Listening posts
    posts = [(4, 6), (3, 1), (8, 5), (5, 5), (3, 7)]
    lp_rows = []
    for idx, (pr, pc) in enumerate(posts):
        d = math.hypot(pr - file_pos[0], pc - file_pos[1])
        fol = round(rng.uniform(0.1, 0.95), 2)
        dbm = round(-42.0 - 6.0 * d - 10.0 * fol + rng.uniform(-0.8, 0.8), 1)
        lp_rows.append({"post_id": f"L{idx+1}", "row": pr, "col": pc, "foliage": fol, "strength_dbm": dbm})
    pd.DataFrame(lp_rows).to_csv(os.path.join(tmp_dir, "listening_posts.csv"), index=False)

    # SIGINT pings
    pings = []
    for i in range(30):
        px = max(0.5, min(8.5, file_pos[1] + rng.gauss(0, 1.0)))
        py = max(0.5, min(8.5, file_pos[0] + rng.gauss(0, 1.0)))
        pings.append({"ping_id": f"P{i+1:02d}", "x": round(px, 2), "y": round(py, 2)})
    pd.DataFrame(pings).to_csv(os.path.join(tmp_dir, "sigint_pings.csv"), index=False)

    # Live intel
    intel_rows = [
        {"report_id": "R01", "row": file_pos[0], "col": file_pos[1], "claim": "FILE", "source": "DRONE", "age_hrs": 4.0, "corroborations": 4, "signal": 0.8},
        {"report_id": "R02", "row": mines_list[0][0], "col": mines_list[0][1], "claim": "MINE", "source": "SATELLITE", "age_hrs": 2.0, "corroborations": 3, "signal": 0.7},
    ]
    pd.DataFrame(intel_rows).to_csv(os.path.join(tmp_dir, "intel_live.csv"), index=False)
    return map_json


def run_all_80_tests():
    results = []
    tmp_base = os.path.join(ROOT_DIR, "tests", "_tmp_maps")
    os.makedirs(tmp_base, exist_ok=True)

    def record(case_id, category, name, passed, detail=""):
        results.append((case_id, category, name, passed, detail))
        status = "PASS" if passed else "FAIL"
        print(f"[{case_id:02d}/80] [{status}] {category:15s} | {name:42s} | {detail}")

    # =========================================================================
    # CASES 1-2: Official Practice Maps
    # =========================================================================
    for idx, mname in enumerate(["map_A", "map_B"], 1):
        sim = Sim.practice(mname, kit_dir=ROOT_DIR)
        t0 = time.time()
        run_agent(sim)
        dt = time.time() - t0
        s = sim.summary()
        ok = s["file_extracted"] and s["agent_alive"] and s["actions_used"] <= 100 and dt < 30.0
        record(idx, "OfficialMap", f"Practice {mname}", ok, f"actions={s['actions_used']}, time={dt:.2f}s")

    # =========================================================================
    # CASES 3-12: Specific Geometric & Corner File Maps (10 cases)
    # =========================================================================
    fixed_scenarios = [
        ("Corner (8,8) far diagonal", (8, 8), [(2, 3), (4, 4), (6, 5), (7, 7)]),
        ("Corner (1,8) south-east", (1, 8), [(3, 3), (5, 5), (6, 2)]),
        ("Corner (8,1) north-west", (8, 1), [(2, 2), (4, 5), (6, 3), (7, 6)]),
        ("Adjacent-ish (2,2)", (2, 2), [(5, 5), (6, 6), (7, 7)]),
        ("Center (4,4) guarded", (4, 4), [(3, 4), (4, 3), (5, 5), (6, 6)]),
        ("Center (5,5) 5-mine ring", (5, 5), [(4, 5), (5, 4), (6, 5), (2, 7), (7, 2)]),
        ("Edge (1,5) mine wall north", (1, 5), [(2, 4), (2, 5), (2, 6), (5, 5)]),
        ("Edge (5,1) mine wall east", (5, 1), [(4, 2), (5, 2), (6, 2), (7, 7)]),
        ("Edge (8,5) north edge", (8, 5), [(7, 4), (7, 5), (7, 6), (3, 3), (4, 4)]),
        ("Edge (5,8) east edge", (5, 8), [(4, 7), (5, 7), (6, 7), (3, 2)]),
    ]
    for idx, (label, fpos, mines) in enumerate(fixed_scenarios, 3):
        tdir = os.path.join(tmp_base, f"case_{idx}")
        mjson = generate_synthetic_map_files(tdir, fpos, mines, seed=1000 + idx)
        sim = Sim(mjson, tdir, os.path.join(ROOT_DIR, "data"))
        run_agent(sim)
        s = sim.summary()
        ok = s["file_extracted"] and s["agent_alive"] and s["actions_used"] <= 100
        record(idx, "FixedGeometry", label, ok, f"actions={s['actions_used']}, alive={s['agent_alive']}")

    # =========================================================================
    # CASES 13-47: 35 Diverse Randomized Valid Maps (3, 4, or 5 mines)
    # =========================================================================
    reserved = {(1, 1), (1, 2), (2, 1)}
    all_cells = [(r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1) if (r, c) not in reserved]

    for idx in range(13, 48):
        rng = random.Random(2000 + idx)
        num_mines = [3, 4, 5][idx % 3]
        while True:
            fpos = rng.choice(all_cells)
            rem = [c for c in all_cells if c != fpos]
            mines = rng.sample(rem, num_mines)
            if has_safe_path(set(mines), fpos):
                break
        tdir = os.path.join(tmp_base, f"case_{idx}")
        mjson = generate_synthetic_map_files(tdir, fpos, mines, seed=2000 + idx)
        sim = Sim(mjson, tdir, os.path.join(ROOT_DIR, "data"))
        run_agent(sim)
        s = sim.summary()
        ok = s["file_extracted"] and s["agent_alive"] and s["actions_used"] <= 100
        record(idx, "RandomMap", f"Seed {2000+idx} ({num_mines} mines, file={fpos})", ok, f"actions={s['actions_used']}, alive={s['agent_alive']}")

    # =========================================================================
    # CASES 48-57: Knowledge Base TELL & ASK Unit Tests (10 cases)
    # =========================================================================
    kb = KnowledgeBase()
    record(48, "KB_Unit", "Initial MP safe", kb.ask("IS_SAFE", (1, 1)) is True, "")
    record(49, "KB_Unit", "Initial (1,2) and (2,1) safe", kb.ask("IS_SAFE", (1, 2)) and kb.ask("IS_SAFE", (2, 1)), "")
    kb.tell("SAFE", (3, 3))
    record(50, "KB_Unit", "TELL SAFE (3,3)", kb.ask("IS_SAFE", (3, 3)) is True, "")
    kb.tell("MINE", (4, 4))
    record(51, "KB_Unit", "TELL MINE (4,4)", kb.ask("IS_MINE", (4, 4)) is True, "")
    record(52, "KB_Unit", "Mine pruned from file candidates", (4, 4) not in kb.ask("FILE_CANDIDATES"), "")
    kb.tell("SUSPECTED_MINE", (5, 5), 0.85)
    record(53, "KB_Unit", "TELL SUSPECTED_MINE (5,5)", kb.ask("STATUS", (5, 5)) == "SUSPECTED_MINE", "")
    kb.tell("SAFE", (5, 5))
    record(54, "KB_Unit", "SAFE overrides SUSPECTED_MINE", kb.ask("IS_SAFE", (5, 5)) and (5, 5) not in kb.suspected_mines, "")
    kb.tell("VISIT", (1, 1), False, "NONE", "START", 100, False)
    record(55, "KB_Unit", "VISIT updates visited & observations", (1, 1) in kb.visited and kb.ask("OBSERVATION", (1, 1))["tremor"] is False, "")
    kb.tell("FILE_LOCATION", (7, 7))
    record(56, "KB_Unit", "FILE_LOCATION narrows candidates", kb.ask("FILE_CANDIDATES") == {(7, 7)}, "")
    kb.tell("VISIT", (7, 7), False, "NONE", "FOUND_FILE", 80, True)
    record(57, "KB_Unit", "VISIT with has_file=True sets flag", kb.ask("HAS_FILE") is True and kb.ask("ACTIONS_LEFT") == 80, "")

    # =========================================================================
    # CASES 58-67: Deductive Inference Engine Unit Tests (10 cases)
    # =========================================================================
    # 58: Tremor=False propagates all neighbours safe
    kb2 = KnowledgeBase()
    inf2 = InferenceEngine(kb2)
    kb2.tell("VISIT", (3, 3), False, "NONE", "OK", 95, False)
    inf2.infer()
    ok58 = all(kb2.ask("IS_SAFE", n) for n in [(4, 3), (2, 3), (3, 4), (3, 2)])
    record(58, "Inference", "Tremor=False marks 4 neighbours SAFE", ok58, "")

    # 59: Tremor=True with 3 safe neighbours deduces 4th is MINE
    kb3 = KnowledgeBase()
    inf3 = InferenceEngine(kb3)
    kb3.tell("SAFE", (2, 1))
    kb3.tell("SAFE", (1, 2))
    kb3.tell("SAFE", (2, 2))
    kb3.tell("VISIT", (1, 2), True, "NONE", "OK", 98, False)
    inf3.infer()
    record(59, "Inference", "Unit resolution deduces mine at (1,3)", kb3.ask("IS_MINE", (1, 3)), "")

    # 60: Tremor=True with 2 unknown neighbours does NOT guess
    kb4 = KnowledgeBase()
    inf4 = InferenceEngine(kb4)
    kb4.tell("VISIT", (1, 2), True, "NONE", "OK", 98, False)
    inf4.infer()
    record(60, "Inference", "Ambiguous tremor does not guess mine", not kb4.ask("IS_MINE", (1, 3)) and not kb4.ask("IS_MINE", (2, 2)), "")

    # 61: Signal STRONG narrows to Manhattan=1
    kb5 = KnowledgeBase()
    inf5 = InferenceEngine(kb5)
    kb5.tell("VISIT", (4, 4), False, "STRONG", "OK", 90, False)
    inf5.infer()
    record(61, "Inference", "SIGNAL STRONG -> Manhattan=1", kb5.ask("FILE_CANDIDATES") == {(5, 4), (3, 4), (4, 5), (4, 3)}, "")

    # 62: Signal WEAK narrows to Manhattan=2
    kb6 = KnowledgeBase()
    inf6 = InferenceEngine(kb6)
    kb6.tell("VISIT", (4, 4), False, "WEAK", "OK", 90, False)
    inf6.infer()
    c6 = kb6.ask("FILE_CANDIDATES")
    record(62, "Inference", "SIGNAL WEAK -> all Manhattan==2", all(manhattan((4, 4), x) == 2 for x in c6) and len(c6) == 8, "")

    # 63: Signal NONE eliminates Manhattan<=2
    kb7 = KnowledgeBase()
    inf7 = InferenceEngine(kb7)
    kb7.tell("VISIT", (4, 4), False, "NONE", "OK", 90, False)
    inf7.infer()
    c7 = kb7.ask("FILE_CANDIDATES")
    record(63, "Inference", "SIGNAL NONE eliminates Manhattan<=2", all(manhattan((4, 4), x) >= 3 for x in c7), "")

    # 64: Signal STRONG + NONE intersection pinpoints 1 cell
    kb8 = KnowledgeBase()
    inf8 = InferenceEngine(kb8)
    kb8.tell("VISIT", (4, 4), False, "STRONG", "OK", 90, False)
    kb8.tell("VISIT", (2, 4), False, "NONE", "OK", 89, False)  # eliminates (3,4) and (4,4)
    kb8.tell("VISIT", (4, 2), False, "NONE", "OK", 88, False)  # eliminates (4,3)
    kb8.tell("VISIT", (6, 4), False, "NONE", "OK", 87, False)  # eliminates (5,4)
    inf8.infer()
    record(64, "Inference", "Multi-signal intersection pinpoints (4,5)", kb8.ask("FILE_CANDIDATES") == {(4, 5)}, "")

    # 65: 5-mine cap marks all other cells SAFE
    kb9 = KnowledgeBase()
    inf9 = InferenceEngine(kb9)
    for m in [(3, 3), (4, 4), (5, 5), (6, 6), (7, 7)]:
        kb9.tell("MINE", m)
    inf9.infer()
    record(65, "Inference", "5 mines confirmed -> 59 cells SAFE", len(kb9.ask("PROVEN_SAFE")) == 59, "")

    # 66: Chained deduction (Tremor=False unlocks safe -> enables unit resolution)
    kb10 = KnowledgeBase()
    inf10 = InferenceEngine(kb10)
    kb10.tell("VISIT", (1, 2), True, "NONE", "OK", 99, False)
    kb10.tell("VISIT", (2, 1), False, "NONE", "OK", 98, False)  # marks (2,2) SAFE -> (1,3) becomes MINE
    inf10.infer()
    record(66, "Inference", "Chained deduction resolves (1,3) MINE", kb10.ask("IS_MINE", (1, 3)), "")

    # 67: No external solver libraries imported
    import sys as _sys
    prohibited = {"z3", "pysat", "sympy", "pyDatalog"}
    record(67, "Inference", "No prohibited solver libraries loaded", not any(p in _sys.modules for p in prohibited), "")

    # =========================================================================
    # CASES 68-73: ML Models & Trilateration Tests (6 cases)
    # =========================================================================
    intel_clf, signal_mod = get_trained_models(os.path.join(ROOT_DIR, "data"))
    est = TargetEstimator(intel_clf, signal_mod)

    record(68, "ML_Model", "Intel classifier accuracy > 0.70", intel_clf.metrics.get("accuracy", 0) > 0.70, f"acc={intel_clf.metrics.get('accuracy', 0):.3f}")
    record(69, "ML_Model", "Intel classifier ROC-AUC > 0.75", intel_clf.metrics.get("roc_auc", 0) > 0.75, f"auc={intel_clf.metrics.get('roc_auc', 0):.3f}")
    record(70, "ML_Model", "Signal forward R2 > 0.95", signal_mod.metrics.get("forward_r2", 0) > 0.95, f"r2={signal_mod.metrics.get('forward_r2', 0):.4f}")
    record(71, "ML_Model", "Signal inverse R2 > 0.95", signal_mod.metrics.get("inverse_r2", 0) > 0.95, f"r2={signal_mod.metrics.get('inverse_r2', 0):.4f}")

    best_a, _ = est.estimate_file_location(
        os.path.join(ROOT_DIR, "maps/map_A/listening_posts.csv"),
        os.path.join(ROOT_DIR, "maps/map_A/sigint_pings.csv"),
        os.path.join(ROOT_DIR, "maps/map_A/intel_live.csv")
    )
    record(72, "ML_Model", "Map A trilateration exact (1,8)", best_a == (1, 8), f"pred={best_a}")

    best_b, _ = est.estimate_file_location(
        os.path.join(ROOT_DIR, "maps/map_B/listening_posts.csv"),
        os.path.join(ROOT_DIR, "maps/map_B/sigint_pings.csv"),
        os.path.join(ROOT_DIR, "maps/map_B/intel_live.csv")
    )
    record(73, "ML_Model", "Map B trilateration exact (8,1)", best_b == (8, 1), f"pred={best_b}")

    # =========================================================================
    # CASES 74-80: Navigation, Safety & Budget Guard Tests (7 cases)
    # =========================================================================
    # 74: BFS avoids confirmed mine
    kb_n1 = KnowledgeBase()
    kb_n1.tell("SAFE", (1, 2))
    kb_n1.tell("MINE", (2, 1))
    kb_n1.tell("SAFE", (2, 2))
    nav1 = Navigator(kb_n1)
    p1 = nav1.find_safe_path((1, 1), (2, 2))
    record(74, "Navigation", "BFS routes around confirmed mine", p1 == [(1, 1), (1, 2), (2, 2)], f"path={p1}")

    # 75: Return to MP and EXTRACT when has_file=True
    kb_n2 = KnowledgeBase()
    kb_n2.tell("VISIT", (1, 1), False, "NONE", "START", 100, False)
    kb_n2.tell("VISIT", (1, 2), False, "NONE", "FOUND_FILE", 99, True)
    nav2 = Navigator(kb_n2)
    act75 = nav2.decide_next_action((1, 2))
    record(75, "Navigation", "Moves W to MP when holding file", act75 == ("MOVE", "W"), f"act={act75}")

    # 76: Issues EXTRACT at MP when holding file
    act76 = nav2.decide_next_action((1, 1))
    record(76, "Navigation", "Issues EXTRACT at MP with file", act76 == ("EXTRACT",), f"act={act76}")

    # 77: Budget guard retreats towards MP when actions_left is critical
    kb_n3 = KnowledgeBase()
    kb_n3.tell("SAFE", (1, 3))
    kb_n3.tell("SAFE", (1, 4))
    kb_n3.tell("VISIT", (1, 4), False, "NONE", "OK", 5, False)  # dist home=3, actions_left=5 <= 3+3
    nav3 = Navigator(kb_n3)
    act77 = nav3.decide_next_action((1, 4))
    record(77, "Navigation", "Budget guard retreats W towards MP", act77 == ("MOVE", "W"), f"act={act77}")

    # 78: Never enters proven mine in risk fallback
    kb_n4 = KnowledgeBase()
    kb_n4.tell("MINE", (2, 1))
    kb_n4.tell("VISIT", (1, 1), True, "NONE", "OK", 95, False)
    nav4 = Navigator(kb_n4)
    act78 = nav4.decide_next_action((1, 1))
    record(78, "Navigation", "Never steps onto proven MINE (2,1)", act78 != ("MOVE", "N"), f"act={act78}")

    # 79: Unreachable target returns None from BFS
    kb_n5 = KnowledgeBase()
    p79 = Navigator(kb_n5).find_safe_path((1, 1), (8, 8))
    record(79, "Navigation", "Unreachable safe goal returns None", p79 is None, "")

    # 80: Cardinal action directions match sim.py orientation
    from navigation import cell_to_action
    ok80 = (
        cell_to_action((4, 4), (5, 4)) == ("MOVE", "N")
        and cell_to_action((4, 4), (3, 4)) == ("MOVE", "S")
        and cell_to_action((4, 4), (4, 5)) == ("MOVE", "E")
        and cell_to_action((4, 4), (4, 3)) == ("MOVE", "W")
    )
    record(80, "Navigation", "Cardinal N/S/E/W match sim.py", ok80, "")

    # Cleanup temp maps
    shutil.rmtree(tmp_base, ignore_errors=True)

    passed_count = sum(1 for r in results if r[3])
    print("\n" + "=" * 75)
    print(f"TEST SUMMARY: {passed_count} / {len(results)} TEST CASES PASSED")
    print("=" * 75)
    if passed_count != len(results):
        sys.exit(1)


if __name__ == "__main__":
    run_all_80_tests()
