# SENTINEL test-suite

Place this `tests/` folder in the project root (next to `agent.py`, `sim.py`, `data/`, `maps/`).

```bash
pip install pytest
python -m pytest tests -v                 # everything
python -m pytest tests/test_sim.py -v     # simulator only (no agent modules needed)
python -m pytest tests -k reasoning       # KB / inference / navigation
python -m pytest tests -k end_to_end -s   # full missions (prints maps on failure)
```

| File | What it checks |
|------|----------------|
| `test_sim.py` | Simulator rules (moves, tremor, signal, mines, extract, budget) and that each `maps/*.json` is valid |
| `test_reasoning.py` | KnowledgeBase, InferenceEngine (mine elimination, fixpoint, no false mines), Navigator (no proven-mine steps, EXTRACT at MP) |
| `test_ml_and_logging.py` | Models train, probabilities in [0,1], file estimate on grid, TraceLogger writes output |
| `test_end_to_end.py` | Whole agent on practice maps + 6 synthetic layouts (alive, within budget, extracts when reachable), determinism, trace.log |

Tests that need `data/` or `maps/` skip automatically if those folders are missing.
