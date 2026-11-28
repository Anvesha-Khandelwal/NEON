"""
navigation.py – Navigation and Strategy Module for Operation DEAD DROP
=======================================================================
Implements:
1. Safe BFS pathfinding through proven safe cells.
2. Mission Phase Management:
   - INFILTRATION: Navigate and expand safe frontier towards the target file.
   - RECOVERY: Collect the classified file.
   - EXTRACTION: Navigate back to Mission Point (1, 1) and EXTRACT.
3. Strict Safety & Budget Preservation:
   - Never enter a cell marked MINE.
   - Tracks remaining action budget; aborts to MP if budget is critically low.
   - Avoids redundant re-visiting and loops.
"""

from __future__ import annotations
from collections import deque
from typing import Any
from knowledge_base import KnowledgeBase, MP, SIZE, SAFE, MINE, DIRS, neighbours, manhattan


def cell_to_action(current: tuple[int, int], nxt: tuple[int, int]) -> tuple[str, str]:
    """Converts a step from current to nxt into a MOVE action."""
    dr = nxt[0] - current[0]
    dc = nxt[1] - current[1]
    for direction, (ddr, ddc) in DIRS.items():
        if ddr == dr and ddc == dc:
            return ("MOVE", direction)
    raise ValueError(f"Cannot move directly from {current} to {nxt}")


class Navigator:
    """Autonomous navigation controller for Operation DEAD DROP."""

    def __init__(self, kb: KnowledgeBase):
        self.kb = kb
        self.planned_path: list[tuple[int, int]] = []

    def find_safe_path(
        self,
        start: tuple[int, int],
        goal: tuple[int, int],
        extra_allowed: set[tuple[int, int]] | None = None
    ) -> list[tuple[int, int]] | None:
        """
        BFS to find the shortest path from start to goal passing only through
        cells in proven_safe (plus any optional extra_allowed cells).
        Returns list of coordinates [start, ..., goal] or None if unreachable.
        """
        if start == goal:
            return [start]

        allowed = self.kb.ask("PROVEN_SAFE")
        if extra_allowed:
            allowed = allowed | extra_allowed

        queue = deque([[start]])
        visited = {start}

        while queue:
            path = queue.popleft()
            curr = path[-1]

            for nxt in neighbours(curr):
                if nxt == goal:
                    return path + [nxt]
                if nxt in allowed and nxt not in visited:
                    visited.add(nxt)
                    queue.append(path + [nxt])

        return None

    def decide_next_action(self, current_pos: tuple[int, int]) -> tuple[Any, ...]:
        """
        Decides the optimal next action based on current state and beliefs.
        """
        actions_left = self.kb.ask("ACTIONS_LEFT")
        has_file = self.kb.ask("HAS_FILE")

        # ---------------------------------------------------------------------
        # 1. EXTRACTION PHASE: Agent has file -> return to MP and extract
        # ---------------------------------------------------------------------
        if has_file:
            if current_pos == MP:
                return ("EXTRACT",)

            # Route back to MP via proven safe cells
            path_to_mp = self.find_safe_path(current_pos, MP)
            if path_to_mp and len(path_to_mp) >= 2:
                nxt_step = path_to_mp[1]
                return cell_to_action(current_pos, nxt_step)
            # Fallback: if somehow pure safe path is missing, use visited cells
            visited_path = self.find_safe_path(current_pos, MP, extra_allowed=self.kb.visited)
            if visited_path and len(visited_path) >= 2:
                return cell_to_action(current_pos, visited_path[1])
            return ("EXTRACT",)

        # ---------------------------------------------------------------------
        # 2. BUDGET SAFETY CHECK: reserve enough actions to return to MP
        # ---------------------------------------------------------------------
        path_home = self.find_safe_path(current_pos, MP)
        dist_home = (len(path_home) - 1) if path_home else manhattan(current_pos, MP)
        if actions_left <= dist_home + 3:
            # Critical budget: abort mission and retreat to MP safely
            if current_pos == MP:
                return ("EXTRACT",)
            if path_home and len(path_home) >= 2:
                return cell_to_action(current_pos, path_home[1])

        # ---------------------------------------------------------------------
        # 3. TARGET FILE PLANNING: Target predicted by ML or narrowed by Signal
        # ---------------------------------------------------------------------
        target_file = self.kb.ask("FILE_TARGET")

        # If file target is reached
        if current_pos == target_file:
            # Step onto file automatically gives file; if not extracted, we should have has_file
            pass

        # Check if direct safe path to target file exists
        # Note: A file cell cannot have a mine (Rule: never on same cell)
        if target_file and target_file not in self.kb.proven_mines:
            direct_path = self.find_safe_path(current_pos, target_file, extra_allowed={target_file})
            if direct_path and len(direct_path) >= 2:
                # If target is safe or adjacent to safe path
                nxt_step = direct_path[1]
                return cell_to_action(current_pos, nxt_step)

        # ---------------------------------------------------------------------
        # 4. EXPLORATION OF UNVISITED SAFE CELLS TOWARDS TARGET
        # ---------------------------------------------------------------------
        unvisited_safe = self.kb.ask("UNVISITED_SAFE")
        if unvisited_safe:
            # Pick the unvisited safe cell that is closest to target_file
            # with tie-breaker for shortest path from current
            best_cell = None
            best_cost = float("inf")
            best_path = None

            for cell in unvisited_safe:
                path = self.find_safe_path(current_pos, cell)
                if path:
                    cost = (len(path) - 1) + 1.5 * (manhattan(cell, target_file) if target_file else 0)
                    if cost < best_cost:
                        best_cost = cost
                        best_cell = cell
                        best_path = path

            if best_path and len(best_path) >= 2:
                return cell_to_action(current_pos, best_path[1])

        # ---------------------------------------------------------------------
        # 5. RISK FRONTIER FALLBACK (when all proven safe cells are visited)
        # ---------------------------------------------------------------------
        # Find adjacent unexplored cells that are NOT confirmed mines
        candidate_steps = []
        for nxt in neighbours(current_pos):
            if nxt in self.kb.proven_mines:
                continue
            status = self.kb.ask("STATUS", nxt)
            risk = 0.0

            # Penalize suspected mines
            if status == "SUSPECTED_MINE":
                risk += self.kb.suspected_mines.get(nxt, 5.0) * 10.0
            elif status == "UNKNOWN":
                # Check how many neighbouring tremor observations surround nxt
                unexplained_tremors = 0
                for obs_pos, obs in self.kb.observations.items():
                    if obs["tremor"] and nxt in neighbours(obs_pos):
                        # Has this tremor been explained by a confirmed mine?
                        if not any(m in neighbours(obs_pos) for m in self.kb.proven_mines):
                            unexplained_tremors += 1
                risk += unexplained_tremors * 15.0

            dist_t = manhattan(nxt, target_file) if target_file else 0
            candidate_steps.append((risk, dist_t, nxt))

        if candidate_steps:
            # Sort by lowest risk, then distance to target
            candidate_steps.sort(key=lambda x: (x[0], x[1]))
            chosen_nxt = candidate_steps[0][2]
            return cell_to_action(current_pos, chosen_nxt)

        # Fallback default: retreat towards MP
        if path_home and len(path_home) >= 2:
            return cell_to_action(current_pos, path_home[1])

        return ("EXTRACT",)
