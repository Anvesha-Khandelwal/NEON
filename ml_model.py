"""
ml_model.py – Machine Learning Module for Operation DEAD DROP
==============================================================
Contains:
1. IntelAccuracyClassifier:
   - Trained on intel_history.csv using scikit-learn.
   - Evaluates credibility of intelligence reports (predicts 'accurate').
2. SignalCalibrationModel:
   - Trained on ping_calibration.csv using GradientBoostingRegressor.
   - Models relationship between distance, foliage, and signal strength (dBm).
   - Inverts to predict physical distance from (strength_dbm, foliage).
3. TargetEstimator:
   - Performs trilateration using listening_posts.csv and the calibration model.
   - Clusters / analyzes intercepted SIGINT pings (sigint_pings.csv).
   - Synthesizes ML outputs to pinpoint the most probable classified file cell.
"""

from __future__ import annotations
import os
import math
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import accuracy_score, roc_auc_score, r2_score, mean_squared_error, f1_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
INTEL_MODEL_PATH = os.path.join(MODELS_DIR, "intel_classifier.joblib")
DIST_MODEL_PATH = os.path.join(MODELS_DIR, "distance_regressor.joblib")
FWD_MODEL_PATH = os.path.join(MODELS_DIR, "forward_signal_regressor.joblib")
METRICS_PATH = os.path.join(MODELS_DIR, "metrics.json")


class IntelAccuracyClassifier:
    """Classifies whether an intelligence report is accurate based on its metadata."""

    def __init__(self):
        self.pipeline: Pipeline | None = None
        self.metrics: dict = {}

    def train(self, csv_path: str) -> dict:
        df = pd.read_csv(csv_path)
        features = ["source", "claim", "age_hrs", "corroborations", "signal"]
        target = "accurate"

        X = df[features]
        y = df[target]

        preprocessor = ColumnTransformer([
            ("num", StandardScaler(), ["age_hrs", "corroborations", "signal"]),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), ["source", "claim"])
        ])

        self.pipeline = Pipeline([
            ("prep", preprocessor),
            ("clf", LogisticRegression(random_state=42, max_iter=1000))
        ])

        self.pipeline.fit(X, y)
        preds = self.pipeline.predict(X)
        probs = self.pipeline.predict_proba(X)[:, 1]

        self.metrics = {
            "accuracy": float(accuracy_score(y, preds)),
            "f1": float(f1_score(y, preds)),
            "roc_auc": float(roc_auc_score(y, probs)),
        }
        return self.metrics

    def predict_credibility(self, reports_df: pd.DataFrame) -> np.ndarray:
        """Returns array of P(accurate == 1) for each report row."""
        if self.pipeline is None:
            raise RuntimeError("Model is not trained.")
        features = ["source", "claim", "age_hrs", "corroborations", "signal"]
        return self.pipeline.predict_proba(reports_df[features])[:, 1]


class SignalCalibrationModel:
    """Models RF signal physics: (distance, foliage) <-> strength_dbm."""

    def __init__(self):
        self.fwd_model: GradientBoostingRegressor | None = None
        self.inv_model: GradientBoostingRegressor | None = None
        self.metrics: dict = {}

    def train(self, csv_path: str) -> dict:
        df = pd.read_csv(csv_path)

        # Forward model: (distance, foliage) -> strength_dbm
        X_fwd = df[["distance", "foliage"]]
        y_fwd = df["strength_dbm"]
        self.fwd_model = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42)
        self.fwd_model.fit(X_fwd, y_fwd)
        pred_fwd = self.fwd_model.predict(X_fwd)

        # Inverse model: (strength_dbm, foliage) -> distance
        X_inv = df[["strength_dbm", "foliage"]]
        y_inv = df["distance"]
        self.inv_model = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42)
        self.inv_model.fit(X_inv, y_inv)
        pred_inv = self.inv_model.predict(X_inv)

        self.metrics = {
            "forward_r2": float(r2_score(y_fwd, pred_fwd)),
            "forward_rmse": float(np.sqrt(mean_squared_error(y_fwd, pred_fwd))),
            "inverse_r2": float(r2_score(y_inv, pred_inv)),
            "inverse_rmse": float(np.sqrt(mean_squared_error(y_inv, pred_inv))),
        }
        return self.metrics

    def predict_distance(self, strength_dbm: float | np.ndarray, foliage: float | np.ndarray) -> np.ndarray:
        if self.inv_model is None:
            raise RuntimeError("Model is not trained.")
        if np.isscalar(strength_dbm):
            X = pd.DataFrame([{"strength_dbm": strength_dbm, "foliage": foliage}])
        else:
            X = pd.DataFrame({"strength_dbm": strength_dbm, "foliage": foliage})
        return self.inv_model.predict(X)


class TargetEstimator:
    """Synthesizes listening posts trilateration, SIGINT pings, and live intel."""

    def __init__(self, intel_classifier: IntelAccuracyClassifier, signal_model: SignalCalibrationModel):
        self.intel_clf = intel_classifier
        self.signal_mod = signal_model

    def estimate_file_location(
        self,
        listening_posts_path: str | None,
        sigint_pings_path: str | None,
        intel_live_path: str | None,
        grid_size: int = 8
    ) -> tuple[tuple[int, int], dict[tuple[int, int], float]]:
        """
        Calculates likelihood scores for all cells (r, c) on the grid.
        Returns ((best_row, best_col), score_map).
        """
        cell_scores = { (r, c): 0.0 for r in range(1, grid_size + 1) for c in range(1, grid_size + 1) }

        # 1. Trilateration with Listening Posts
        if listening_posts_path and os.path.exists(listening_posts_path):
            lp_df = pd.read_csv(listening_posts_path)
            if not lp_df.empty:
                predicted_dists = self.signal_mod.predict_distance(
                    lp_df["strength_dbm"], lp_df["foliage"]
                )
                for r in range(1, grid_size + 1):
                    for c in range(1, grid_size + 1):
                        sq_err = 0.0
                        for idx, row in lp_df.iterrows():
                            d = math.hypot(row["row"] - r, row["col"] - c)
                            sq_err += (d - predicted_dists[idx]) ** 2
                        rmse = math.sqrt(sq_err / len(lp_df))
                        cell_scores[(r, c)] += 10.0 / (1.0 + rmse)

        # 2. SIGINT Pings Density (Gaussian Kernel Density Estimation)
        if sigint_pings_path and os.path.exists(sigint_pings_path):
            pings_df = pd.read_csv(sigint_pings_path)
            if not pings_df.empty:
                # x maps to column, y maps to row
                xs = pings_df["x"].values
                ys = pings_df["y"].values
                bandwidth = 1.5
                for (r, c) in cell_scores:
                    # Bivariate Gaussian kernel density across intercepted pings
                    sq_dists = ((r - ys) ** 2) + ((c - xs) ** 2)
                    kde_score = np.sum(np.exp(-sq_dists / (2.0 * (bandwidth ** 2))))
                    cell_scores[(r, c)] += 6.0 * (kde_score / len(pings_df))

        # 3. Live Intel Reports
        if intel_live_path and os.path.exists(intel_live_path):
            intel_df = pd.read_csv(intel_live_path)
            if not intel_df.empty:
                probs = self.intel_clf.predict_credibility(intel_df)
                for idx, row in intel_df.iterrows():
                    r, c = int(row["row"]), int(row["col"])
                    if not (1 <= r <= grid_size and 1 <= c <= grid_size):
                        continue
                    prob = probs[idx]
                    if row["claim"] == "FILE":
                        cell_scores[(r, c)] += 8.0 * (prob - 0.5)
                    elif row["claim"] == "MINE" and prob > 0.7:
                        cell_scores[(r, c)] -= 15.0 * prob

        best_cell = max(cell_scores.keys(), key=lambda cell: cell_scores[cell])
        return best_cell, cell_scores


def get_trained_models(data_dir: str) -> tuple[IntelAccuracyClassifier, SignalCalibrationModel]:
    """Loads cached models or trains fresh models from data_dir."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    intel_clf = IntelAccuracyClassifier()
    signal_mod = SignalCalibrationModel()

    # Try loading cached models
    if os.path.exists(INTEL_MODEL_PATH) and os.path.exists(DIST_MODEL_PATH) and os.path.exists(FWD_MODEL_PATH):
        try:
            intel_clf.pipeline = joblib.load(INTEL_MODEL_PATH)
            signal_mod.inv_model = joblib.load(DIST_MODEL_PATH)
            signal_mod.fwd_model = joblib.load(FWD_MODEL_PATH)
            if os.path.exists(METRICS_PATH):
                with open(METRICS_PATH) as f:
                    cached_metrics = json.load(f)
                intel_clf.metrics = cached_metrics.get("intel", {})
                signal_mod.metrics = cached_metrics.get("signal", {})
            return intel_clf, signal_mod
        except Exception:
            pass

    # Train fresh
    intel_csv = os.path.join(data_dir, "intel_history.csv")
    cal_csv = os.path.join(data_dir, "ping_calibration.csv")

    if os.path.exists(intel_csv):
        intel_clf.train(intel_csv)
        joblib.dump(intel_clf.pipeline, INTEL_MODEL_PATH)

    if os.path.exists(cal_csv):
        signal_mod.train(cal_csv)
        joblib.dump(signal_mod.inv_model, DIST_MODEL_PATH)
        joblib.dump(signal_mod.fwd_model, FWD_MODEL_PATH)

    with open(METRICS_PATH, "w") as f:
        json.dump({"intel": intel_clf.metrics, "signal": signal_mod.metrics}, f)

    return intel_clf, signal_mod

if __name__ == "__main__":
    data_dir = os.path.join(BASE_DIR, "data")
    intel_clf, signal_mod = get_trained_models(data_dir)
    print("Retrained models successfully!")
    print("Intel Metrics:", json.dumps(intel_clf.metrics, indent=2))
    print("Signal Metrics:", json.dumps(signal_mod.metrics, indent=2))
