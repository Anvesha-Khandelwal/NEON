# Operation DEAD DROP – Autonomous AI Agent & Mission Control Dashboard

An autonomous AI agent and interactive mission command dashboard built for **Operation DEAD DROP**. The system navigates an $8 \times 8$ mined battlefield sector, analyzes multi-source intelligence reports, locates a hidden classified file, retrieves it, and safely extracts at Mission Point (1, 1) within a 100-action budget and 30-second execution envelope.

---

## 1. System Architecture

```
                                  ┌────────────────────────┐
                                  │       Simulator        │
                                  │       (sim.py)         │
                                  └──────────┬─────────────┘
                                             │ percept
                                             ▼
                                  ┌────────────────────────┐
                                  │      agent.py          │
                                  │   (run controller)     │
                                  └──┬─────────┬─────────┬─┘
                                     │         │         │
                 ┌───────────────────┘         │         └───────────────────┐
                 ▼                             ▼                             ▼
    ┌────────────────────────┐    ┌────────────────────────┐    ┌────────────────────────┐
    │       ml_model.py      │    │   knowledge_base.py    │    │      inference.py      │
    │ • Intel Classifier     │    │ • Grid Belief Map      │    │ • Forward Chaining     │
    │ • Ping Calibration     │───▶│ • Proven Safe / Mines  │◀───│ • Unit Resolution      │
    │ • Physical Inversion   │    │ • File Candidates      │    │ • Distance Constraints │
    │ • 64-Cell Trilateration│    │ • TELL & ASK Interface │    │ (Pure Python / No z3)  │
    └────────────────────────┘    └──────────┬─────────────┘    └────────────────────────┘
                                             │
                                             ▼
                                  ┌────────────────────────┐
                                  │     navigation.py      │
                                  │ • BFS Shortest Paths   │
                                  │ • Safe Exploration     │
                                  │ • Extraction to (1, 1) │
                                  │ • Action Budget Guard  │
                                  └──────────┬─────────────┘
                                             │
                                             ▼
                      ┌──────────────────────────────────────────────┐
                      │    app.py (Web Mission Control Dashboard)    │
                      │ • Tactical Login & Officer Authentication    │
                      │ • Interactive 8x8 Tactical Sector Grid       │
                      │ • Step-by-Step Playback Controller           │
                      │ • Real-Time Seismic Tremor & Signal HUD      │
                      │ • Custom Border Sector Generator             │
                      └──────────────────────────────────────────────┘
```

---

## 2. Interactive Mission Control Dashboard & Login

The project includes a web-based tactical dashboard (`app.py`) for live mission monitoring and automated execution.

### Key Capabilities
- **Tactical Authentication**: Login screen with officer call-signs, access credentials, and instant guest entry.
- **Interactive 8x8 Border Sector Map**:
  - Grid visualization in $8 \times 8$ Cartesian space (Row 1 South to Row 8 North, Col 1 West to Col 8 East).
  - Visual markers: Mission Point (1,1), pulsing Agent locator, Classified File dossier, Mines, and calibrated Listening Posts.
  - Recon Overlays: Toggle Satellite Recon (reveal mines), Trilateration Heatmap, and SIGINT RF Scatter.
- **Automated Step-by-Step Playback**:
  - One-click `⚡ RUN AUTONOMOUS AGENT` runs `agent.py` and records frame-by-frame telemetry.
  - Full playback controls: Play, Pause, Next Step, Previous Step, Reset, Scrubbable Timeline slider, and variable playback speeds (0.5x, 1x, 2x, 5x, Instant).
- **Sensory Telemetry HUD**:
  - Real-time coordinates `(row, col)`.
  - Dynamic seismic tremor alert (Quiet vs Active vibration warning).
  - Proximity signal indicator (STRONG, WEAK, NONE).
  - 100-action budget countdown meter.
- **Machine Learning & Deductions Stream**:
  - Live table of pre-mission listening posts and RF signals.
  - Intelligence report credibility scoring ($P(\text{accurate})$).
  - Real-time terminal streaming pure-Python logical deductions.
- **Border Sector Generator**:
  - Generate randomized border sector battlefields with custom mine densities, listening posts, and SIGINT pings.

---

## 3. Required AI Components

### A. Machine Learning (`ml_model.py`)
- **Intel Reliability Classifier**: Trained on `data/intel_history.csv` (600 historical records) using Logistic Regression with scaled features and one-hot encoding.
  - **Accuracy**: $76.7\%$ | **ROC-AUC**: $0.832$ | **F1-Score**: $0.761$ (5-Fold CV).
- **Physical Signal Calibration**: Trained on `data/ping_calibration.csv` (200 physical samples) using Gradient Boosting Regressors.
  - **Forward Model** ($(\text{dist}, \text{foliage}) \to \text{dBm}$): $R^2 = 0.9917$, $\text{RMSE} = 1.76\text{ dBm}$.
  - **Inverse Model** ($(\text{dBm}, \text{foliage}) \to \text{dist}$): $R^2 = 0.9930$, $\text{MAE} = 0.184\text{ units}$.
- **Trilateration & SIGINT Fusion**:
  - Exact target localization before taking a single step:
    - **Map A**: Predicted `(1, 8)` $\to$ True file is `(1, 8)` (0.0 error).
    - **Map B**: Predicted `(8, 1)` $\to$ True file is `(8, 1)` (0.0 error).

### B. Knowledge Base (`knowledge_base.py`)
- Spatial memory maintaining cell beliefs: `SAFE`, `MINE`, `SUSPECTED_MINE`, and `UNKNOWN`.
- Initial guarantee: Mission Point `(1, 1)` and immediate neighbors `(1, 2)` and `(2, 1)` are known `SAFE`.
- Clean `TELL` and `ASK` interfaces for facts, queries, and candidates.

### C. Logical Reasoning Engine (`inference.py`)
- Pure Python implementation without external logic libraries (no `z3`, `pysat`, `sympy.logic`, `pyDatalog`).
- Iterative forward chaining and unit resolution:
  1. $\neg \text{Tremor}(P) \implies \forall N \in \text{nbrs}(P), \text{SAFE}(N)$
  2. $\text{Tremor}(P) \land |\{N \in \text{nbrs}(P) \mid \neg \text{SAFE}(N)\}| = 1 \implies \text{MINE}(N)$
  3. $\text{SIGNAL} == \text{STRONG} \implies \text{Manhattan}(P, \text{File}) = 1$
  4. $\text{SIGNAL} == \text{WEAK} \implies \text{Manhattan}(P, \text{File}) = 2$
  5. $\text{SIGNAL} == \text{NONE} \land \neg \text{HasFile} \implies \text{Manhattan}(P, \text{File}) \ge 3$
  6. Mutex: Mines and file never share a cell; confirmed mines are pruned from file candidates.
  7. 5 confirmed mines $\implies$ all remaining cells are `SAFE`.

### D. Navigation & Safe Strategy (`navigation.py`)
- BFS shortest pathfinder traversing strictly through proven `SAFE` cells.
- Reserve budget protection: agent retreats safely to MP if remaining actions $\le \text{dist}(\text{pos}, \text{MP}) + 3$.
- Immediate extraction upon reaching MP `(1, 1)` carrying the file.

---

## 4. Verification & Evaluation Results

| Map / Scenario | Classified File | Mines Avoided | Mission Outcome | Actions Used (Budget: 100) | Execution Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Map A** | `(1, 8)` | Avoided all 4 mines | **SUCCESS (EXTRACTED)** | **15** / 100 | **< 0.8 s** |
| **Map B** | `(8, 1)` | Avoided all 5 mines | **SUCCESS (EXTRACTED)** | **33** / 100 | **< 0.9 s** |
| **Unseen Map 101** | `(3, 3)` | Avoided all 3 mines | **SUCCESS (EXTRACTED)** | **11** / 100 | **< 0.3 s** |
| **Unseen Map 202** | `(1, 5)` | Avoided all 4 mines | **SUCCESS (EXTRACTED)** | **9** / 100 | **< 0.3 s** |
| **Unseen Map 303** | `(5, 1)` | Avoided all 3 mines | **SUCCESS (EXTRACTED)** | **15** / 100 | **< 0.4 s** |

Zero mine detonations across all tests.

---

## 5. How to Run

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Launch Interactive Web Dashboard
```bash
python app.py
```
Open **http://localhost:5000** in your browser:
- Log in with Call-sign: `COMMANDER` / Passcode: `DEADDROP2026` (or click **Quick Access**).
- Select sector map (`map_A`, `map_B`, or generate a custom border map).
- Click `⚡ RUN AUTONOMOUS AGENT` and enjoy full visual playback!

### Run Practice CLI Evaluation
```bash
python run_practice.py map_A
python run_practice.py map_B --trace
```

### Generated Artifacts
- `trace.log`: Complete step-by-step log with sensory percepts, deductions, justifications, and ASCII grid snapshots.
- `ML_Report.pdf`: One-page publication report with figures, ROC/CV charts, calibration curves, and trilateration heatmaps.
