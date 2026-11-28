"""
agent.py – Main Autonomous Agent for Operation DEAD DROP
=========================================================
Entry point required by the hackathon organizers:
    from agent import run
    run(sim)

Never change the run(sim) function signature.
"""

from __future__ import annotations
import os
import sys

# Ensure local modules are accessible
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import pandas as pd
from knowledge_base import KnowledgeBase, MP, SIZE, SAFE, MINE
from inference import InferenceEngine
from navigation import Navigator
from ml_model import get_trained_models, TargetEstimator
from trace_logger import TraceLogger


def render_belief_grid(kb: KnowledgeBase, current_pos: tuple[int, int]) -> str:
    """ASCII representation of agent beliefs for trace logging."""
    rows = []
    for r in range(SIZE, 0, -1):
        line = []
        for c in range(1, SIZE + 1):
            cell = (r, c)
            if cell == current_pos:
                ch = "@"
            elif cell in kb.proven_mines:
                ch = "X"
            elif cell in kb.visited:
                ch = "."
            elif cell == kb.ask("FILE_TARGET"):
                ch = "F"
            elif cell in kb.proven_safe:
                ch = "s"
            elif cell in kb.suspected_mines:
                ch = "m"
            else:
                ch = "~"
            line.append(ch)
        rows.append(f"  {r}  " + " ".join(line))
    rows.append("     " + " ".join(str(c) for c in range(1, SIZE + 1)))
    rows.append("  @:agent  .:visited  s:proven_safe  X:mine  m:suspected  F:target_file  ~:unknown")
    return "\n".join(rows)


def run(sim):
    """
    Main autonomous mission controller called by the evaluator.
    """
    logger = TraceLogger()

    # 1. Access data paths provided by simulator
    intel_hist_path = sim.data_path("intel_history.csv")
    cal_path = sim.data_path("ping_calibration.csv")
    data_dir = os.path.dirname(intel_hist_path)

    intel_live_path = sim.map_path("intel_live.csv")
    lp_path = sim.map_path("listening_posts.csv")
    sigint_path = sim.map_path("sigint_pings.csv")

    # 2. Machine Learning Initialization
    intel_clf, signal_mod = get_trained_models(data_dir)
    estimator = TargetEstimator(intel_clf, signal_mod)

    # 3. Pre-mission SIGINT & Intelligence Synthesis
    predicted_file, file_scores = estimator.estimate_file_location(
        lp_path if os.path.exists(lp_path) else None,
        sigint_path if os.path.exists(sigint_path) else None,
        intel_live_path if os.path.exists(intel_live_path) else None
    )

    ml_metrics = {
        "Target File Estimate": str(predicted_file),
        "Confidence Score": f"{file_scores.get(predicted_file, 0.0):.2f}",
        "Intel Classifier Accuracy": f"{intel_clf.metrics.get('accuracy', 0.0):.3f}",
        "Signal Inverse R2": f"{signal_mod.metrics.get('inverse_r2', 0.0):.3f}"
    }
    logger.log_ml_summary(ml_metrics)

    # 4. Initialize Knowledge Base & Logical Reasoning
    kb = KnowledgeBase()
    kb.tell("FILE_PREDICTION", predicted_file)

    # Incorporate reliable pre-mission intel into KB
    if os.path.exists(intel_live_path):
        intel_df = pd.read_csv(intel_live_path)
        if not intel_df.empty:
            probs = intel_clf.predict_credibility(intel_df)
            for idx, row in intel_df.iterrows():
                r, c = int(row["row"]), int(row["col"])
                prob = probs[idx]
                if row["claim"] == "MINE" and prob >= 0.70:
                    kb.tell("SUSPECTED_MINE", (r, c), float(prob))
                elif row["claim"] == "CLEAR" and prob >= 0.90:
                    pass

    inference_engine = InferenceEngine(kb)
    navigator = Navigator(kb)

    # 5. Reset simulator and start mission
    percept = sim.reset()

    while not percept["mission_over"]:
        pos = percept["pos"]

        # Record percept in Knowledge Base
        kb.tell(
            "VISIT",
            pos,
            percept["tremor"],
            percept["signal"],
            percept["last_result"],
            percept["actions_left"],
            percept["has_file"]
        )

        # Run deductive inference (forward chaining / constraint propagation)
        new_deductions_count = inference_engine.infer()
        deductions_list = []
        if new_deductions_count > 0:
            deductions_list.append(f"Deduced {new_deductions_count} new state constraints.")
        if kb.ask("PROVEN_MINES"):
            deductions_list.append(f"Confirmed Mines: {sorted(list(kb.ask('PROVEN_MINES')))}")
        deductions_list.append(f"File Candidates Remaining: {len(kb.ask('FILE_CANDIDATES'))}")

        # Autonomous Decision Making
        action = navigator.decide_next_action(pos)

        # Format justification
        if action[0] == "EXTRACT":
            justification = "At Mission Point (1, 1) with classified file. Completing extraction."
        elif kb.ask("HAS_FILE"):
            justification = f"Returning to MP (1, 1) carrying classified file via safe BFS path."
        elif pos == predicted_file:
            justification = f"Reached target file cell {pos}. Collecting file."
        else:
            justification = f"Navigating towards target file {kb.ask('FILE_TARGET')} along proven safe cells."

        grid_snap = render_belief_grid(kb, pos)

        # Step simulator
        next_percept = sim.step(action)

        # Log action step
        logger.log_step(
            percept=percept,
            inferences=deductions_list,
            action=action,
            justification=justification,
            result=next_percept,
            grid_snapshot=grid_snap
        )

        percept = next_percept

    # 6. Mission Concluded
    summary = sim.summary()
    success = summary.get("file_extracted", False)
    actions_used = summary.get("actions_used", 100 - percept.get("actions_left", 0))

    if success:
        reason = "Classified file successfully collected and extracted at Mission Point (1, 1)."
    elif not percept.get("agent_alive", True):
        reason = "Agent stepped on a hidden mine."
    else:
        reason = "Action budget exhausted before extraction."

    logger.log_mission_outcome(success, actions_used, reason)
