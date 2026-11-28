"""
app.py – Web Mission Control & Autonomous Dashboard for Operation DEAD DROP
=============================================================================
Provides:
- Tactical authentication (Login / Logout).
- Interactive 8x8 sector maps without leaking hidden mine/file coordinates.
- Autonomous agent execution with step-by-step telemetry, planned BFS route,
  and categorized inference events.
- Real calculated ML metrics endpoint (/api/ml-report).
- Border map generator with listening posts and SIGINT simulation.
"""

from __future__ import annotations
import os
import sys
import json
import random
import math
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_file, send_from_directory, session

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sim import Sim, SIZE, MP, DIRS, neighbours, manhattan
from knowledge_base import KnowledgeBase, SAFE, MINE, UNKNOWN, SUSPECTED_MINE
from inference import InferenceEngine
from navigation import Navigator
from ml_model import get_trained_models, TargetEstimator

app = Flask(__name__, template_folder="templates", static_folder="static")
app.secret_key = "sentinel_operation_dead_drop_secret_key"

intel_clf, signal_mod = get_trained_models(os.path.join(_HERE, "data"))
target_estimator = TargetEstimator(intel_clf, signal_mod)


def load_map_metadata(map_name: str) -> dict:
    """
    Reads map metadata and pre-mission intelligence files.
    Does NOT expose hidden mine coordinates or hidden file coordinates.
    """
    json_path = os.path.join(_HERE, "maps", f"{map_name}.json")
    map_dir = os.path.join(_HERE, "maps", map_name)

    if not os.path.exists(json_path):
        return {}

    with open(json_path) as f:
        meta = json.load(f)

    lp_path = os.path.join(map_dir, "listening_posts.csv")
    listening_posts = []
    if os.path.exists(lp_path):
        lp_df = pd.read_csv(lp_path)
        if not lp_df.empty and signal_mod.inv_model is not None:
            pred_dists = signal_mod.predict_distance(lp_df["strength_dbm"], lp_df["foliage"])
            lp_df["pred_distance"] = [round(float(d), 2) for d in pred_dists]
        listening_posts = lp_df.to_dict(orient="records")

    pings_path = os.path.join(map_dir, "sigint_pings.csv")
    sigint_pings = []
    if os.path.exists(pings_path):
        p_df = pd.read_csv(pings_path)
        sigint_pings = p_df.to_dict(orient="records")

    intel_path = os.path.join(map_dir, "intel_live.csv")
    intel_reports = []
    if os.path.exists(intel_path):
        i_df = pd.read_csv(intel_path)
        if not i_df.empty:
            probs = intel_clf.predict_credibility(i_df)
            i_df["credibility"] = [round(float(p), 3) for p in probs]
            intel_reports = i_df.to_dict(orient="records")

    est_target, scores = target_estimator.estimate_file_location(
        lp_path if os.path.exists(lp_path) else None,
        pings_path if os.path.exists(pings_path) else None,
        intel_path if os.path.exists(intel_path) else None
    )

    score_grid = {f"{r}_{c}": round(scores.get((r, c), 0.0), 2) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)}

    return {
        "name": map_name,
        "size": meta.get("size", 8),
        "actions": meta.get("actions", 100),
        "threat_count": len(meta.get("mines", [])),
        "listening_posts": listening_posts,
        "sigint_pings": sigint_pings,
        "intel_reports": intel_reports,
        "ml_target_estimate": list(est_target),
        "trilateration_scores": score_grid
    }


def execute_agent_mission(map_name: str) -> dict:
    """
    Executes agent.py logic step-by-step on the specified map,
    capturing frame-by-frame telemetry, planned routes, and categorized events.
    """
    sim = Sim.practice(map_name, kit_dir=_HERE)
    percept = sim.reset()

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

    intel_eval_logs = []
    if os.path.exists(intel_path):
        intel_df = pd.read_csv(intel_path)
        if not intel_df.empty:
            probs = intel_clf.predict_credibility(intel_df)
            for idx, row in intel_df.iterrows():
                r, c = int(row["row"]), int(row["col"])
                prob = float(probs[idx])
                if row["claim"] == "MINE" and prob >= 0.70:
                    kb.tell("SUSPECTED_MINE", (r, c), prob)
                    intel_eval_logs.append(f"Report {row['report_id']} ({row['source']}): MINE at ({r},{c}) flagged (ML confidence {prob*100:.0f}%).")

    inference_engine = InferenceEngine(kb)
    navigator = Navigator(kb)

    frames = []
    step_num = 0
    discovered_file_pos = None

    while not percept["mission_over"]:
        step_num += 1
        pos = percept["pos"]
        before_safe = len(kb.proven_safe)
        before_mines = len(kb.proven_mines)
        before_cands = len(kb.file_candidates)

        kb.tell(
            "VISIT",
            pos,
            percept["tremor"],
            percept["signal"],
            percept["last_result"],
            percept["actions_left"],
            percept["has_file"]
        )

        if percept["has_file"] and discovered_file_pos is None:
            discovered_file_pos = list(pos)

        inference_engine.infer()

        new_safe = len(kb.proven_safe) - before_safe
        new_mines = len(kb.proven_mines) - before_mines
        pruned_cands = before_cands - len(kb.file_candidates)

        events = []
        tremor_txt = "TREMOR DETECTED" if percept["tremor"] else "NO TREMOR"
        events.append({"type": "OBSERVATION", "text": f"At {pos}: {tremor_txt}, Signal={percept['signal']}."})

        if step_num == 1 and intel_eval_logs:
            for ilog in intel_eval_logs[:2]:
                events.append({"type": "INTELLIGENCE", "text": ilog})

        if new_safe > 0:
            events.append({"type": "INFERENCE", "text": f"Confirmed {new_safe} new safe cell(s) from negative tremor observations."})
        if new_mines > 0:
            events.append({"type": "INFERENCE", "text": f"Unit resolution confirmed mine(s): {sorted(list(kb.proven_mines))}."})
        if pruned_cands > 0:
            events.append({"type": "LOGIC", "text": f"Eliminated {pruned_cands} file candidate(s); {len(kb.file_candidates)} remaining."})

        action = navigator.decide_next_action(pos)

        # Compute planned route for visualization
        planned_route = []
        if kb.has_file:
            p = navigator.find_safe_path(pos, MP)
            if p:
                planned_route = [list(x) for x in p]
        else:
            target = kb.ask("FILE_TARGET")
            if target:
                p = navigator.find_safe_path(pos, target, extra_allowed={target})
                if p:
                    planned_route = [list(x) for x in p]

        if planned_route:
            events.append({"type": "NAVIGATION", "text": f"BFS safe route calculated ({len(planned_route)-1} steps) to {planned_route[-1]}."})

        # Tactical reasoning
        if action[0] == "EXTRACT":
            reason = "At Mission Point (1, 1) with classified file secured. Executing extraction protocol."
            events.append({"type": "EXTRACTION", "text": "Executing EXTRACT at Mission Point (1, 1)."})
        elif kb.ask("HAS_FILE"):
            reason = f"Classified file secured. Returning to Mission Point (1, 1) via verified safe BFS route."
            events.append({"type": "ACTION", "text": f"Moving {action[1]} towards Mission Point (1, 1)."})
        else:
            target = kb.ask("FILE_TARGET")
            reason = f"Advancing {action[1]} through verified safe cells towards ML/SIGINT target estimate {target}."
            events.append({"type": "ACTION", "text": f"Moving {action[1]} from {pos}."})

        belief_snapshot = {}
        for r in range(1, SIZE + 1):
            for c in range(1, SIZE + 1):
                cell = (r, c)
                belief_snapshot[f"{r}_{c}"] = {
                    "status": kb.ask("STATUS", cell),
                    "visited": cell in kb.visited,
                    "is_mine": cell in kb.proven_mines,
                    "is_suspected": cell in kb.suspected_mines,
                    "is_target_est": cell == kb.ask("FILE_TARGET")
                }

        next_percept = sim.step(action)
        if next_percept["has_file"] and discovered_file_pos is None:
            discovered_file_pos = list(next_percept["pos"])
            events.append({"type": "MISSION", "text": f"Classified file retrieved at {next_percept['pos']}!"})

        exec_state = "RUNNING"
        if next_percept["last_result"] == "EXTRACTED":
            exec_state = "EXTRACTED"
        elif not next_percept["agent_alive"]:
            exec_state = "FAILED"
        elif action[0] == "EXTRACT":
            exec_state = "EXTRACTING"
        elif next_percept["has_file"]:
            exec_state = "RETURNING"

        frame = {
            "step": step_num,
            "pos": list(pos),
            "next_pos": list(next_percept["pos"]),
            "action": list(action),
            "reason": reason,
            "tremor": bool(percept["tremor"]),
            "signal": percept["signal"],
            "has_file": bool(percept["has_file"]),
            "next_has_file": bool(next_percept["has_file"]),
            "discovered_file_pos": discovered_file_pos,
            "actions_left": percept["actions_left"],
            "next_actions_left": next_percept["actions_left"],
            "last_result": next_percept["last_result"],
            "exec_state": exec_state,
            "planned_route": planned_route,
            "events": events,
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
        "discovered_file_pos": discovered_file_pos,
        "total_steps": len(frames),
        "frames": frames
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/reports/<path:filename>")
def serve_reports(filename):
    return send_from_directory(os.path.join(_HERE, "reports"), filename)


@app.route("/api/auth/status")
def auth_status():
    logged_in = session.get("logged_in", False)
    return jsonify({
        "logged_in": logged_in,
        "callsign": session.get("callsign", "OPERATOR-01"),
        "clearance": session.get("clearance", "LEVEL-5")
    })


@app.route("/api/auth/login", methods=["POST"])
def login():
    data = request.json or {}
    callsign = data.get("callsign", "COMMANDER").strip().upper() or "COMMANDER"
    session["logged_in"] = True
    session["callsign"] = callsign
    session["clearance"] = "LEVEL-5"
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
                map_list.append(os.path.splitext(f)[0])
    return jsonify({"maps": map_list})


@app.route("/api/map/<name>")
def get_map_details(name):
    meta = load_map_metadata(name)
    if not meta:
        return jsonify({"error": "Map not found"}), 404
    return jsonify(meta)


@app.route("/api/run/<map_name>", methods=["POST"])
def run_agent_endpoint(map_name):
    try:
        results = execute_agent_mission(map_name)
        return jsonify(results)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/ml-report")
def get_ml_report_data():
    """Calculates and returns genuine ML evaluation metrics without fabricated values."""
    intel_csv = os.path.join(_HERE, "data", "intel_history.csv")
    cal_csv = os.path.join(_HERE, "data", "ping_calibration.csv")

    df_intel = pd.read_csv(intel_csv)
    df_cal = pd.read_csv(cal_csv)

    # Real 80/20 split evaluation on intel_history
    X_i = df_intel[["source", "claim", "age_hrs", "corroborations", "signal"]]
    y_i = df_intel["accurate"]
    X_tr, X_te, y_tr, y_te = train_test_split(X_i, y_i, test_size=0.2, stratify=y_i, random_state=42)

    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.linear_model import LogisticRegression

    prep = ColumnTransformer([
        ("num", StandardScaler(), ["age_hrs", "corroborations", "signal"]),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), ["source", "claim"])
    ])
    clf = Pipeline([("prep", prep), ("clf", LogisticRegression(random_state=42, max_iter=1000))])
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)
    y_prob = clf.predict_proba(X_te)[:, 1]
    cm = confusion_matrix(y_te, y_pred).tolist()

    # Feature importance from logistic regression coefficients
    feature_names = clf.named_steps["prep"].get_feature_names_out().tolist()
    coefs = clf.named_steps["clf"].coef_[0].tolist()
    feat_imp = sorted(
        [{"feature": f.replace("num__", "").replace("cat__", ""), "weight": round(abs(c), 4), "raw": round(c, 4)}
         for f, c in zip(feature_names, coefs)],
        key=lambda x: x["weight"], reverse=True
    )

    return jsonify({
        "intel_model": {
            "name": "Logistic Regression (StandardScaler + OneHotEncoder)",
            "dataset_size": int(len(df_intel)),
            "split": f"{len(X_tr)} train / {len(X_te)} test (80/20 stratified)",
            "accuracy": round(float(accuracy_score(y_te, y_pred)), 4),
            "precision": round(float(precision_score(y_te, y_pred)), 4),
            "recall": round(float(recall_score(y_te, y_pred)), 4),
            "f1": round(float(f1_score(y_te, y_pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_te, y_prob)), 4),
            "confusion_matrix": cm,
            "feature_importance": feat_imp
        },
        "signal_model": {
            "name": "Gradient Boosting Regressor (Forward & Inverse)",
            "dataset_size": int(len(df_cal)),
            "forward_r2": round(float(signal_mod.metrics.get("forward_r2", 0.0)), 4),
            "forward_rmse": round(float(signal_mod.metrics.get("forward_rmse", 0.0)), 4),
            "inverse_r2": round(float(signal_mod.metrics.get("inverse_r2", 0.0)), 4),
            "inverse_rmse": round(float(signal_mod.metrics.get("inverse_rmse", 0.0)), 4)
        },
        "charts": {
            "confusion_matrix": "/reports/confusion_matrix.png" if os.path.exists(os.path.join(_HERE, "reports/confusion_matrix.png")) else None,
            "roc_curve": "/reports/roc_curve.png" if os.path.exists(os.path.join(_HERE, "reports/roc_curve.png")) else None,
            "sigint_clusters": "/reports/sigint_clusters.png" if os.path.exists(os.path.join(_HERE, "reports/sigint_clusters.png")) else None
        }
    })


@app.route("/api/generate-border-map", methods=["POST"])
def generate_border_map():
    data = request.json or {}
    sector_name = data.get("name", f"border_sector_{random.randint(100, 999)}").strip()
    num_mines = int(data.get("mines", random.randint(3, 5)))

    reserved = {(1, 1), (1, 2), (2, 1)}
    all_cells = [(r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1) if (r, c) not in reserved]

    file_cell = random.choice(all_cells)
    all_cells.remove(file_cell)
    mine_cells = random.sample(all_cells, min(num_mines, len(all_cells)))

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

    post_locs = [(4, 6), (3, 1), (8, 5), (5, 5), (3, 7)]
    lp_rows = []
    for idx, (pr, pc) in enumerate(post_locs):
        dist = math.hypot(pr - file_cell[0], pc - file_cell[1])
        foliage = round(random.uniform(0.15, 0.95), 2)
        pred_dbm = -50.0 - (dist * 6.5) - (foliage * 12.0) + random.uniform(-1.0, 1.0)
        lp_rows.append({
            "post_id": f"L{idx+1}",
            "row": pr,
            "col": pc,
            "foliage": foliage,
            "strength_dbm": round(pred_dbm, 1)
        })
    pd.DataFrame(lp_rows).to_csv(os.path.join(map_dir, "listening_posts.csv"), index=False)

    pings = []
    for i in range(40):
        px = max(0.5, min(8.5, file_cell[1] + random.gauss(0, 1.2)))
        py = max(0.5, min(8.5, file_cell[0] + random.gauss(0, 1.2)))
        pings.append({"ping_id": f"P{i+1:02d}", "x": round(px, 2), "y": round(py, 2)})
    pd.DataFrame(pings).to_csv(os.path.join(map_dir, "sigint_pings.csv"), index=False)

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
    print(f"Starting Operation DEAD DROP Command Centre on http://localhost:{port} ...")
    app.run(host="127.0.0.1", port=port, debug=False)
