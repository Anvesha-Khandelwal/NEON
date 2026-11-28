# SENTINEL – Operation Dead Drop

Autonomous AI agent for the Operation Dead Drop hackathon.  
Finds a hidden classified file in an 8×8 mined sector and returns safely to the Mission Point.

---

## Project Description

SENTINEL is a software-only autonomous agent that:

1. Explores an unknown 8×8 grid.
2. Avoids hidden mines using sensor-derived logical inference.
3. Uses Machine Learning to evaluate intelligence reports.
4. Localises the classified file using signal trilateration and SIGINT clustering.
5. Plans safe routes using BFS over proven-safe cells.
6. Retrieves the file and executes EXTRACT at the Mission Point.
7. Logs every percept, deduction, and decision to `trace.log`.

---

## Environment Description

| Property         | Value |
|------------------|-------|
| Grid size        | 8 × 8 |
| Coordinates      | (row, col), row 1 = south, row 8 = north |
| Start / MP       | (1, 1) |
| Always safe      | (1,1), (1,2), (2,1) |
| Mines            | 3–5 hidden mines |
| Classified file  | Exactly 1, never on a mine cell |
| Action budget    | 100 |
| Directions       | N (row+1), S (row-1), E (col+1), W (col-1) |

**Sensors:**
- `tremor` — True if any of the 4 adjacent cells contains a mine.
- `signal` — STRONG (file is 1 cell away), WEAK (2 cells), NONE (≥3 cells or file held).

---

## PEAS Analysis

| Element     | Description |
|-------------|-------------|
| Performance | File extracted alive within 100 actions |
| Environment | 8×8 grid, hidden mines and file, stochastic intel |
| Actuators   | MOVE N/E/S/W, EXTRACT |
| Sensors     | pos, tremor, signal, last_result, agent_alive, has_file, actions_left |

---

## Architecture

```
agent.py          – Mission controller (run(sim) entry point)
knowledge_base.py – 8×8 belief grid, TELL / ASK API
inference.py      – Level 1: propositional constraint propagation
                    Level 2: FOL engine (Horn clauses, unification,
                             forward & backward chaining)
navigation.py     – BFS pathfinding, risk-frontier fallback, action selection
ml_model.py       – IntelAccuracyClassifier, SignalCalibrationModel, TargetEstimator
trace_logger.py   – Structured trace.log writer
```

---

## Algorithms

| Component          | Algorithm |
|--------------------|-----------|
| Mine inference     | Propositional constraint propagation (forward chaining to fixpoint) |
| File localisation  | Signal STRONG/WEAK/NONE constraints + ML trilateration |
| FOL reasoning      | Horn clauses, Robinson unification, forward & backward chaining |
| Pathfinding        | BFS over proven-safe cells; risk-frontier fallback for unexplored cells |
| Intel classification | Logistic Regression (Pipeline with StandardScaler + OneHotEncoder) |
| Signal calibration | Gradient Boosting Regressor (forward + inverse) |
| SIGINT evidence    | Ping centroid proximity scoring |
| File targeting     | TargetEstimator: trilateration + SIGINT + live intel scoring |

---

## Team Roles

| Member | Responsibility |
|--------|---------------|
| 1      | Knowledge Base, propositional rules, sensor inference |
| 2      | Navigation (BFS), FOL engine, mission execution |
| 3      | ML classifier, calibration model, ROC/AUC, threshold selection |
| 4      | TargetEstimator, intel integration, trace logger, README |

---

## Installation

```bash
pip install scikit-learn numpy pandas matplotlib joblib
```

Python 3.10+ required.

---

## Execution

```bash
# Run on practice map A
python run_practice.py map_A

# Run on practice map B
python run_practice.py map_B

# Run with action trace
python run_practice.py map_A --trace
```

---

## Output Files

| File                        | Description |
|-----------------------------|-------------|
| `trace.log`                 | Full step-by-step decision trace |
| `reports/ml_report.md`      | ML model metrics and analysis |
| `reports/confusion_matrix.png` | Confusion matrix for intel classifier |
| `reports/roc_curve.png`     | ROC curve for intel classifier |
| `models/`                   | Cached trained models (joblib) |

---

## Limitations

1. The stub `sim.py` included is for practice only. Place the real organizer `sim.py` at the project root without modification.
2. ML predictions are supporting evidence. Sensor-derived facts always override intel.
3. If no safe path to the file exists, the agent uses a risk-frontier fallback (explicitly labelled, not claimed as safe).
4. The agent does not use deep learning or external APIs.
5. Scoring is deterministic on the same map; different maps may require more or fewer actions depending on mine layout.
