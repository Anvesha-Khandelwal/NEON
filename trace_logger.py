"""
trace_logger.py – Structured Trace Logger for Operation DEAD DROP
==================================================================
Writes a structured trace.log recording:
- Every step number and agent position.
- Sensory percepts (tremor, signal, alive, file held, actions left).
- Deductions made by the inference engine.
- Chosen action and tactical justification.
- Result of action.
- Grid belief map snapshot.
- Final mission outcome.
"""

from __future__ import annotations
import os
from datetime import datetime
from typing import Any

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class TraceLogger:

    def __init__(self, path: str | None = None) -> None:
        # Default: write to cwd so monkeypatch / tmp_path work in tests.
        # Callers that want the project root can pass an explicit path.
        if path is None:
            path = os.path.join(os.getcwd(), "trace.log")
        self.path = path
        self.step = 0
        self._open_log()

    def _open_log(self) -> None:
        with open(self.path, "w") as f:
            f.write(f"{'='*70}\n")
            f.write(f"  OPERATION DEAD DROP – AUTONOMOUS AGENT TRACE LOG\n")
            f.write(f"  Started : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"{'='*70}\n\n")

    def log_ml_summary(self, metrics: dict[str, Any]) -> None:
        with open(self.path, "a") as f:
            f.write(f"{'='*60}\n")
            f.write("MACHINE LEARNING PRE-MISSION INTELLIGENCE\n")
            f.write(f"{'='*60}\n")
            for k, v in metrics.items():
                f.write(f"  {k:28s}: {v}\n")
            f.write("\n")

    def log_step(
        self,
        percept: dict[str, Any],
        inferences: list[str],
        action: tuple[Any, ...],
        justification: str,
        result: dict[str, Any] | None = None,
        grid_snapshot: str = "",
    ) -> None:
        self.step += 1
        alive = percept.get("agent_alive", percept.get("alive", True))
        has_file = percept.get("has_file", percept.get("found", False))
        actions_left = percept.get("actions_left", "?")

        lines = [
            f"{'─'*60}",
            f"STEP {self.step:>3} | Actions Remaining: {actions_left}",
            f"{'─'*60}",
            f"POSITION  : {percept.get('pos')}",
            f"ALIVE     : {alive}",
            f"TREMOR    : {percept.get('tremor')}",
            f"SIGNAL    : {percept.get('signal')}",
            f"FILE HELD : {has_file}",
            "",
            "LOGICAL INFERENCES:",
        ]
        if inferences:
            for inf in inferences:
                lines.append(f"  • {inf}")
        else:
            lines.append("  (No new facts deduced)")

        lines += [
            "",
            f"ACTION    : {action}",
            f"REASON    : {justification}",
        ]

        if result:
            r_alive = result.get("agent_alive", result.get("alive", True))
            r_file = result.get("has_file", result.get("found", False))
            r_res = result.get("last_result", result.get("result", "?"))
            lines += [
                "",
                "RESULT:",
                f"  last_result  = {r_res}",
                f"  agent_alive  = {r_alive}",
                f"  pos          = {result.get('pos')}",
                f"  has_file     = {r_file}",
                f"  mission_over = {result.get('mission_over', False)}",
            ]

        if grid_snapshot:
            lines += ["", "GRID BELIEF SNAPSHOT:", grid_snapshot]

        lines.append("")
        entry = "\n".join(lines)
        with open(self.path, "a") as f:
            f.write(entry + "\n")

    def log_mission_outcome(self, success: bool, actions_used: int, reason: str) -> None:
        with open(self.path, "a") as f:
            f.write(f"{'='*60}\n")
            f.write("MISSION OUTCOME\n")
            f.write(f"{'='*60}\n")
            f.write(f"  Result       : {'SUCCESS' if success else 'FAILURE'}\n")
            f.write(f"  Actions Used : {actions_used}\n")
            f.write(f"  Reason       : {reason}\n")
            f.write(f"  Ended        : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"{'='*60}\n")
        print(f"[TRACE] Log written to {self.path}")
