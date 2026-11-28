"""
knowledge_base.py – Knowledge Base for Operation DEAD DROP
==========================================================
Maintains agent beliefs, visited cells, sensory observations,
proven safe cells, confirmed mines, suspected mines, and file candidates.

Exposes clean TELL and ASK APIs.
Coordinates: (row, col) with 1 <= row, col <= 8.
Row 1 is South, Row 8 is North. Col 1 is West, Col 8 is East.
MP is (1, 1).
"""

from __future__ import annotations
from typing import Any

SIZE = 8
MP = (1, 1)

# Movement offsets
DIRS = {
    "N": (1, 0),
    "S": (-1, 0),
    "E": (0, 1),
    "W": (0, -1)
}

# Cell status constants
SAFE = "SAFE"
MINE = "MINE"
UNKNOWN = "UNKNOWN"
SUSPECTED_MINE = "SUSPECTED_MINE"


def manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def in_bounds(cell: tuple[int, int]) -> bool:
    return 1 <= cell[0] <= SIZE and 1 <= cell[1] <= SIZE


def neighbours(cell: tuple[int, int]) -> list[tuple[int, int]]:
    r, c = cell
    res = []
    for dr, dc in DIRS.values():
        nr, nc = r + dr, c + dc
        if 1 <= nr <= SIZE and 1 <= nc <= SIZE:
            res.append((nr, nc))
    return res


class KnowledgeBase:
    """Stores all facts, beliefs, and queries for the 8x8 battlefield."""

    def __init__(self):
        # Grid belief map: cell -> SAFE | MINE | UNKNOWN | SUSPECTED_MINE
        self.grid: dict[tuple[int, int], str] = {
            (r, c): UNKNOWN for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)
        }
        # Pre-mission guaranteed safe cells
        for safe_cell in [MP, (1, 2), (2, 1)]:
            self.grid[safe_cell] = SAFE

        self.visited: set[tuple[int, int]] = set()
        self.observations: dict[tuple[int, int], dict[str, Any]] = {}

        self.proven_mines: set[tuple[int, int]] = set()
        self.proven_safe: set[tuple[int, int]] = {MP, (1, 2), (2, 1)}
        self.suspected_mines: dict[tuple[int, int], float] = {}

        # File candidates: initially all cells except MP and its clear neighbours
        self.file_candidates: set[tuple[int, int]] = {
            (r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)
            if (r, c) not in {MP, (1, 2), (2, 1)}
        }
        self.predicted_file: tuple[int, int] | None = None
        self.has_file: bool = False
        self.file_location: tuple[int, int] | None = None

        self.actions_used: int = 0
        self.actions_left: int = 100

    # -------------------------------------------------------------------------
    # TELL INTERFACE
    # -------------------------------------------------------------------------
    def tell(self, statement: str, *args: Any) -> None:
        """
        Record information into the Knowledge Base.
        Supported statements:
          - ("VISIT", pos, tremor, signal, result, actions_left, has_file)
          - ("SAFE", cell)
          - ("MINE", cell)
          - ("SUSPECTED_MINE", cell, prob)
          - ("FILE_PREDICTION", cell)
          - ("FILE_LOCATION", cell)
          - ("PRUNE_FILE_CANDIDATE", cell)
        """
        st = statement.upper()
        if st == "VISIT":
            pos, tremor, signal, result, actions_left, has_file = args
            self.visited.add(pos)
            self.grid[pos] = SAFE
            self.proven_safe.add(pos)
            self.observations[pos] = {
                "tremor": tremor,
                "signal": signal,
                "result": result
            }
            self.actions_left = actions_left
            self.actions_used = 100 - actions_left
            if has_file:
                self.has_file = True
                self.file_location = pos
                self.file_candidates = {pos}
        elif st == "SAFE":
            cell = args[0]
            if cell not in self.proven_mines:
                self.grid[cell] = SAFE
                self.proven_safe.add(cell)
                self.suspected_mines.pop(cell, None)
        elif st == "MINE":
            cell = args[0]
            self.grid[cell] = MINE
            self.proven_mines.add(cell)
            self.proven_safe.discard(cell)
            self.file_candidates.discard(cell)  # File and mine never share a cell
        elif st == "SUSPECTED_MINE":
            cell, prob = args[0], args[1]
            if cell not in self.proven_safe and cell not in self.proven_mines:
                self.suspected_mines[cell] = prob
                self.grid[cell] = SUSPECTED_MINE
        elif st == "FILE_PREDICTION":
            self.predicted_file = args[0]
        elif st == "FILE_LOCATION":
            self.file_location = args[0]
            self.file_candidates = {args[0]}
        elif st == "PRUNE_FILE_CANDIDATE":
            cell = args[0]
            self.file_candidates.discard(cell)
        else:
            raise ValueError(f"Unknown TELL statement: {statement}")

    # -------------------------------------------------------------------------
    # ASK INTERFACE
    # -------------------------------------------------------------------------
    def ask(self, query: str, *args: Any) -> Any:
        """
        Query the Knowledge Base.
        Supported queries:
          - "IS_SAFE", cell -> bool
          - "IS_MINE", cell -> bool
          - "STATUS", cell -> SAFE | MINE | UNKNOWN | SUSPECTED_MINE
          - "UNVISITED_SAFE" -> list[cell]
          - "PROVEN_SAFE" -> set[cell]
          - "PROVEN_MINES" -> set[cell]
          - "FILE_CANDIDATES" -> set[cell]
          - "FILE_TARGET" -> cell
          - "OBSERVATION", cell -> dict | None
          - "HAS_FILE" -> bool
          - "ACTIONS_LEFT" -> int
        """
        q = query.upper()
        if q == "IS_SAFE":
            return self.grid.get(args[0]) == SAFE
        elif q == "IS_MINE":
            return self.grid.get(args[0]) == MINE
        elif q == "STATUS":
            return self.grid.get(args[0], UNKNOWN)
        elif q == "UNVISITED_SAFE":
            return [c for c in self.proven_safe if c not in self.visited]
        elif q == "PROVEN_SAFE":
            return self.proven_safe.copy()
        elif q == "PROVEN_MINES":
            return self.proven_mines.copy()
        elif q == "FILE_CANDIDATES":
            return self.file_candidates.copy()
        elif q == "FILE_TARGET":
            if self.file_location:
                return self.file_location
            if self.predicted_file and self.predicted_file in self.file_candidates:
                return self.predicted_file
            if len(self.file_candidates) == 1:
                return next(iter(self.file_candidates))
            if self.predicted_file and self.file_candidates:
                # Nearest candidate to prediction
                return min(self.file_candidates, key=lambda c: manhattan(c, self.predicted_file))
            return next(iter(self.file_candidates)) if self.file_candidates else None
        elif q == "OBSERVATION":
            return self.observations.get(args[0])
        elif q == "HAS_FILE":
            return self.has_file
        elif q == "ACTIONS_LEFT":
            return self.actions_left
        else:
            raise ValueError(f"Unknown ASK query: {query}")
