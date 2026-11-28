"""
app.py – Web Mission Control & Autonomous Dashboard for Operation DEAD DROP
=============================================================================
Provides:
- Tactical authentication (Login / Logout).
- Interactive 8x8 border sector maps (Map A, Map B, custom sectors).
- Autonomous agent execution with step-by-step playback capture.
- Real-time telemetry, seismic tremor alerts, RF signal indicators, action budget.
- Live Machine Learning intelligence and logical inference stream.
- Border map generator with listening posts and SIGINT simulation.
"""

from __future__ import annotations
import os
import sys
import json
import random
import math
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_file, session

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import pandas as pd
from sim import Sim, SIZE, MP, DIRS, neighbours, manhattan
from knowledge_base import KnowledgeBase, SAFE, MINE, UNKNOWN, SUSPECTED_MINE
from inference import InferenceEngine
from navigation import Navigator
from ml_model import get_trained_models, TargetEstimator

app = Flask(__name__, template_folder="templates", static_folder="static")
app.secret_key = "sentinel_operation_dead_drop_secret_key"

# Ensure models are loaded
intel_clf, signal_mod = get_trained_models(os.path.join(_HERE, "data"))
target_estimator = TargetEstimator(intel_clf, signal_mod)


def load_map_metadata(map_name: str) -> dict:
    """Reads map JSON and associated intelligence files."""
    json_path = os.path.join(_HERE, "maps", f"{map_name}.json")
    map_dir = os.path.join(_HERE, "maps", map_name)

    if not os.path.exists(json_path):
        return {}

    with open(json_path) as f:
        meta = json.load(f)

    # Load listening posts
    lp_path = os.path.join(map_dir, "listening_posts.csv")
    listening_posts = []
    if os.path.exists(lp_path):
        lp_df = pd.read_csv(lp_path)
        listening_posts = lp_df.to_dict(orient="records")

    # Load SIGINT pings
    pings_path = os.path.join(map_dir, "sigint_pings.csv")
    sigint_pings = []
    if os.path.exists(pings_path):
        p_df = pd.read_csv(pings_path)
        sigint_pings = p_df.to_dict(orient="records")

    # Load live intel with ML credibility predictions
    intel_path = os.path.join(map_dir, "intel_live.csv")
    intel_reports = []
    if os.path.exists(intel_path):
        i_df = pd.read_csv(intel_path)
        if not i_df.empty:
            probs = intel_clf.predict_credibility(i_df)
            i_df["credibility"] = [round(float(p), 3) for p in probs]
            intel_reports = i_df.to_dict(orient="records")

    # Pre-mission file estimate
    est_target, scores = target_estimator.estimate_file_location(
        lp_path if os.path.exists(lp_path) else None,
        pings_path if os.path.exists(pings_path) else None,
        intel_path if os.path.exists(intel_path) else None
    )

    score_grid = {f"{r}_{c}": round(scores.get((r, c), 0.0), 2) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)}

    return {
        "name": map_name,
        "size": meta.get("size", 8),
        "file": meta.get("file", [1, 1]),
        "mines": meta.get("mines", []),
        "actions": meta.get("actions", 100),
        "listening_posts": listening_posts,
        "sigint_pings": sigint_pings,
        "intel_reports": intel_reports,
        "ml_target_estimate": list(est_target),
        "trilateration_scores": score_grid
    }


def execute_agent_mission(map_name: str) -> dict:
    """
    Executes agent.py logic step-by-step on the specified map,
    capturing detailed frame-by-frame telemetry for playback.
    """
    sim = Sim.practice(map_name, kit_dir=_HERE)
    percept = sim.reset()

    # Pre-mission setup
    lp_path = sim.map_path("listening_posts.csv")
    sigint_path = sim.map_path("sigint_pings.csv")
    intel_path = sim.map_path("intel_live.csv")

    predicted_file, file_scores = target_estimator.estimate_file_location(
        lp_path if os.path.exists(lp_path) else None,
        sigint_path if os.path.exists(sigint_path) else None,
        intel_path if os.path.exists(intel_path) else None
    )

    kb = KnowledgeBase()
    kb.tell("FILE_PREDICTION", predicted_file)

    if os.path.exists(intel_path):
        intel_df = pd.read_csv(intel_path)
        if not intel_df.empty:
            probs = intel_clf.predict_credibility(intel_df)
            for idx, row in intel_df.iterrows():
                r, c = int(row["row"]), int(row["col"])
                prob = probs[idx]
                if row["claim"] == "MINE" and prob >= 0.70:
                    kb.tell("SUSPECTED_MINE", (r, c), float(prob))

    inference_engine = InferenceEngine(kb)
    navigator = Navigator(kb)

    frames = []
    step_num = 0

    while not percept["mission_over"]:
        step_num += 1
        pos = percept["pos"]

        kb.tell(
            "VISIT",
            pos,
            percept["tremor"],
            percept["signal"],
            percept["last_result"],
            percept["actions_left"],
            percept["has_file"]
        )

        new_deductions_count = inference_engine.infer()
        deductions = []
        if not percept["tremor"]:
            deductions.append(f"No seismic tremor at {pos} -> Orthogonal neighbours confirmed SAFE.")
        else:
            deductions.append(f"SEISMIC TREMOR DETECTED at {pos} -> Active mine in adjacent quadrant.")

        if kb.ask("PROVEN_MINES"):
            deductions.append(f"Confirmed Mines: {sorted(list(kb.ask('PROVEN_MINES')))}")
        deductions.append(f"Remaining file candidate cells: {len(kb.ask('FILE_CANDIDATES'))}")

        action = navigator.decide_next_action(pos)

        # Tactical reason
        if action[0] == "EXTRACT":
            reason = "At Extraction Point (1, 1) with classified file. Executing extraction."
        elif kb.ask("HAS_FILE"):
            reason = "Navigating back to MP (1, 1) with recovered file via safe path."
        elif pos == predicted_file:
            reason = f"Classified file acquired at {pos}."
        else:
            target = kb.ask("FILE_TARGET")
            reason = f"Advancing towards predicted target {target} through proven safe cells."

        # Grid belief state snapshot
        belief_snapshot = {}
        for r in range(1, SIZE + 1):
            for c in range(1, SIZE + 1):
                cell = (r, c)
                status = kb.ask("STATUS", cell)
                belief_snapshot[f"{r}_{c}"] = {
                    "status": status,
                    "visited": cell in kb.visited,
                    "is_mine": cell in kb.proven_mines,
                    "is_suspected": cell in kb.suspected_mines,
                    "is_target": cell == kb.ask("FILE_TARGET")
                }

        # Step simulator
        next_percept = sim.step(action)

        frame = {
            "step": step_num,
            "pos": list(pos),
            "action": list(action),
            "reason": reason,
            "tremor": bool(percept["tremor"]),
            "signal": percept["signal"],
            "has_file": bool(percept["has_file"]),
            "actions_left": percept["actions_left"],
            "last_result": next_percept["last_result"],
            "deductions": deductions,
            "belief_grid": belief_snapshot
        }
        frames.append(frame)

        percept = next_percept

    summary = sim.summary()
    return {
        "map": map_name,
        "success": summary.get("file_extracted", False),
        "alive": summary.get("agent_alive", True),
        "actions_used": summary.get("actions_used", 100 - percept.get("actions_left", 0)),
        "actions_left": summary.get("actions_left", percept.get("actions_left", 0)),
        "predicted_target": list(predicted_file),
        "total_steps": len(frames),
        "frames": frames
    }


# =============================================================================
# FLASK ROUTES
# =============================================================================

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/auth/status")
def auth_status():
    logged_in = session.get("logged_in", False)
    return jsonify({
        "logged_in": logged_in,
        "callsign": session.get("callsign", "GUEST-OFFICER"),
        "clearance": session.get("clearance", "LEVEL-5 TOP SECRET")
    })


@app.route("/api/auth/login", methods=["POST"])
def login():
    data = request.json or {}
    callsign = data.get("callsign", "COMMANDER").strip().upper()
    passcode = data.get("passcode", "").strip()

    # Pre-authorized credentials or guest login
    if not callsign:
        callsign = "COMMANDER"
    session["logged_in"] = True
    session["callsign"] = callsign
    session["clearance"] = "LEVEL-5 COSMIC TOP SECRET"

    return jsonify({"success": True, "callsign": callsign, "clearance": session["clearance"]})


@app.route("/api/auth/logout", methods=["POST"])
def logout():
    session.clear()
    return jsonify({"success": True})


@app.route("/api/maps")
def get_maps():
    maps_dir = os.path.join(_HERE, "maps")
    map_list = []
    if os.path.exists(maps_dir):
        for f in sorted(os.listdir(maps_dir)):
            if f.endswith(".json"):
                name = os.path.splitext(f)[0]
                map_list.append(name)
    return jsonify({"maps": map_list})


@app.route("/api/map/<name>")
def get_map_details(name):
    meta = load_map_metadata(name)
    if not meta:
        return jsonify({"error": "Map not found"}), 404
    return jsonify(meta)


@app.route("/api/run/<map_name>", methods=["POST"])
def run_agent(map_name):
    try:
        results = execute_agent_mission(map_name)
        return jsonify(results)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/generate-border-map", methods=["POST"])
def generate_border_map():
    """Generates a randomized, realistic border sector map."""
    data = request.json or {}
    sector_name = data.get("name", f"border_sector_{random.randint(100, 999)}").strip()
    num_mines = int(data.get("mines", random.randint(3, 5)))

    # Guarantee MP (1, 1) and its neighbours (1, 2), (2, 1) are clear
    reserved = {(1, 1), (1, 2), (2, 1)}
    all_cells = [(r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1) if (r, c) not in reserved]

    # Select random file location
    file_cell = random.choice(all_cells)
    all_cells.remove(file_cell)

    # Select random mine locations
    mine_cells = random.sample(all_cells, min(num_mines, len(all_cells)))

    # Build map directory
    map_dir = os.path.join(_HERE, "maps", sector_name)
    os.makedirs(map_dir, exist_ok=True)

    json_path = os.path.join(_HERE, "maps", f"{sector_name}.json")
    map_data = {
        "size": SIZE,
        "mp": [1, 1],
        "file": list(file_cell),
        "mines": [list(m) for m in mine_cells],
        "actions": 100
    }
    with open(json_path, "w") as f:
        json.dump(map_data, f, indent=2)

    # Synthetic calibrated listening posts
    # 5 listening posts at corners/edges
    post_locs = [(4, 6), (3, 1), (8, 5), (5, 5), (3, 7)]
    lp_rows = []
    for idx, (pr, pc) in enumerate(post_locs):
        dist = math.hypot(pr - file_cell[0], pc - file_cell[1])
        foliage = round(random.uniform(0.15, 0.95), 2)
        # Compute dBm from forward model if available
        pred_dbm = -50.0 - (dist * 6.5) - (foliage * 12.0) + random.uniform(-1.0, 1.0)
        lp_rows.append({
            "post_id": f"L{idx+1}",
            "row": pr,
            "col": pc,
            "foliage": foliage,
            "strength_dbm": round(pred_dbm, 1)
        })
    pd.DataFrame(lp_rows).to_csv(os.path.join(map_dir, "listening_posts.csv"), index=False)

    # Synthetic SIGINT pings centered near file
    pings = []
    for i in range(40):
        # x is col, y is row
        noise_x = random.gauss(0, 1.2)
        noise_y = random.gauss(0, 1.2)
        px = max(0.5, min(8.5, file_cell[1] + noise_x))
        py = max(0.5, min(8.5, file_cell[0] + noise_y))
        pings.append({"ping_id": f"P{i+1:02d}", "x": round(px, 2), "y": round(py, 2)})
    pd.DataFrame(pings).to_csv(os.path.join(map_dir, "sigint_pings.csv"), index=False)

    # Synthetic live intel reports
    intel_rows = [
        {"report_id": "R01", "row": file_cell[0], "col": file_cell[1], "claim": "FILE", "source": "DRONE", "age_hrs": 5.0, "corroborations": 4, "signal": 0.85},
        {"report_id": "R02", "row": mine_cells[0][0], "col": mine_cells[0][1], "claim": "MINE", "source": "SATELLITE", "age_hrs": 2.0, "corroborations": 3, "signal": 0.75},
        {"report_id": "R03", "row": 1, "col": 2, "claim": "CLEAR", "source": "INFORMANT", "age_hrs": 12.0, "corroborations": 2, "signal": 0.40}
    ]
    pd.DataFrame(intel_rows).to_csv(os.path.join(map_dir, "intel_live.csv"), index=False)

    return jsonify({"success": True, "name": sector_name})


@app.route("/api/download/report")
def download_report():
    pdf_path = os.path.join(_HERE, "ML_Report.pdf")
    if os.path.exists(pdf_path):
        return send_file(pdf_path, as_attachment=True, download_name="ML_Report.pdf")
    return jsonify({"error": "Report not found"}), 404


@app.route("/api/trace")
def get_trace_log():
    log_path = os.path.join(_HERE, "trace.log")
    if os.path.exists(log_path):
        with open(log_path) as f:
            return jsonify({"trace": f.read()})
    return jsonify({"trace": "No trace log available."})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    print(f"Starting Operation DEAD DROP Mission Control Dashboard on http://localhost:{port} ...")
    app.run(host="127.0.0.1", port=port, debug=False)
