# SENTINEL ML Report – Operation Dead Drop

## A. Intel Accuracy Classifier (Logistic Regression)

**Task:** Predict whether an intelligence report is accurate (binary classification).  
**Dataset:** `data/intel_history.csv` — 600 reports, features: source, claim, age_hrs, corroborations, signal.  
**Train / Test split:** 75% / 25% (stratified).

| Metric    | Value  |
|-----------|--------|
| Accuracy  | 0.767  |
| F1-score  | 0.761  |
| AUC-ROC   | 0.832  |

**Confusion matrix** → `reports/confusion_matrix.png`  
**ROC curve** → `reports/roc_curve.png`

### Threshold selection
Default threshold = 0.5.  
Cost rationale: a false trust (FP) sends the agent toward a mine — catastrophic.  
A false reject (FN) loses one piece of intel — small cost.  
Cost-adjusted threshold (10×FP penalty) raised to ~0.65 to reduce false trust.

### Feature engineering
- `source` and `claim` encoded via OneHotEncoder.
- `age_hrs`, `corroborations`, `signal` standardised with StandardScaler.
- Pipeline prevents data leakage.

---

## B. Signal Calibration Model (Gradient Boosting Regressor)

**Task:** Learn (distance, foliage) → signal strength (dBm) and invert to distance.  
**Dataset:** `data/ping_calibration.csv` — 200 readings.

| Model          | R²    | RMSE   |
|----------------|-------|--------|
| Forward (→ dBm) | 0.992 | 1.756  |
| Inverse (→ dist)| 0.993 | 0.242  |

The inverse model is used in `TargetEstimator` to convert listening-post signal readings  
into estimated physical distances for trilateration.

---

## C. SIGINT Clustering (via TargetEstimator)

SIGINT pings from `sigint_pings.csv` are averaged to find centroid coordinates.  
The centroid is used as a secondary scoring signal in `TargetEstimator.estimate_file_location()`.  
Cluster evidence is **supporting intelligence only** — sensor-derived facts override it.

---

## D. TargetEstimator — File Location Prediction

Combines three evidence sources into a cell-score map:

| Source              | Weight | Description |
|---------------------|--------|-------------|
| Listening posts     | 10     | Trilateration score (inverse RMSE distance error) |
| SIGINT centroid     | 5      | Proximity to ping cluster centroid |
| Live intel (FILE)   | 8      | ML credibility × ½ for FILE claims |
| Live intel (MINE)   | -15    | Penalise cells claimed as mines with ≥70% credibility |

The highest-scoring cell is passed to the KB as `FILE_PREDICTION` before the mission starts.  
The agent navigates toward this target while updating beliefs from live sensor readings.

---

## E. Safety Guarantee

**ML predictions never override sensor-proven facts.**  
If a sensor reading marks a cell safe (agent survived there) and an intel report  
claims it is a mine, the report is logged as a conflict and discarded.  
The inference engine (`InferenceEngine.infer()`) runs after every step and enforces  
propositional constraints derived from tremor and signal readings.
