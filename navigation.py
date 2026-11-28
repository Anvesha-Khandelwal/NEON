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

    def find_risk_path(
        self,
        start: tuple[int, int],
        goal: tuple[int, int],
    ) -> list[tuple[int, int]] | None:
        """
        BFS to find the shortest path from start to goal through any cell that
        is NOT a proven mine.  Used when no safe path exists but we need to
        navigate through unknown territory toward a high-confidence ML target.
        Returns list of coordinates [start, ..., goal] or None if unreachable.
        """
        if start == goal:
            return [start]

        blocked = self.kb.proven_mines

        queue = deque([[start]])
        visited = {start}

        while queue:
            path = queue.popleft()
            curr = path[-1]

            for nxt in neighbours(curr):
                if nxt in blocked or nxt in visited:
                    continue
                if nxt == goal:
                    return path + [nxt]
                visited.add(nxt)
                queue.append(path + [nxt])

        return None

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
            # Pick the unvisited safe cell that is closest to target_file,
            # with a strong target-attraction weight to avoid aimless wandering.
            best_cell = None
            best_cost = float("inf")
            best_path = None

            for cell in unvisited_safe:
                path = self.find_safe_path(current_pos, cell)
                if path:
                    # Strong target pull (weight 3.0) so the agent heads toward
                    # the ML estimate rather than breadth-first exploring.
                    cost = (len(path) - 1) + 3.0 * (manhattan(cell, target_file) if target_file else 0)
                    if cost < best_cost:
                        best_cost = cost
                        best_cell = cell
                        best_path = path

            if best_path and len(best_path) >= 2:
                return cell_to_action(current_pos, best_path[1])

        # ---------------------------------------------------------------------
        # 5. RISK FRONTIER FALLBACK (when all proven safe cells are visited)
        # ---------------------------------------------------------------------
        # Find ALL unvisited non-mine frontier cells adjacent to proven_safe
        proven_safe = self.kb.ask("PROVEN_SAFE")
        frontier_cells: set[tuple[int, int]] = set()
        for sc in proven_safe:
            for nxt in neighbours(sc):
                if nxt not in self.kb.visited and nxt not in self.kb.proven_mines and nxt not in proven_safe:
                    frontier_cells.add(nxt)

        # ---- Pre-filter: skip cells implied as MINE by unit resolution ----
        # If a tremor-cell has exactly ONE unaccounted-for unknown neighbour (this fcell),
        # that cell IS the mine — never step there.
        def is_sole_unexplained_mine(cell: tuple[int, int]) -> bool:
            """Return True if `cell` is the only unproven neighbour that explains
            at least one tremor observation (unit-resolution deduction)."""
            for obs_pos, obs in self.kb.observations.items():
                if not obs["tremor"]:
                    continue
                if any(m in neighbours(obs_pos) for m in self.kb.proven_mines):
                    continue  # this tremor is already explained
                unknown_nbrs = [
                    n for n in neighbours(obs_pos)
                    if n not in self.kb.proven_mines
                    and n not in self.kb.ask("PROVEN_SAFE")
                ]
                if unknown_nbrs == [cell]:
                    return True  # unit resolution → cell is a mine
            return False

        candidate_frontiers = []
        candidate_frontiers_all = []  # includes high-risk, as last resort
        for fcell in frontier_cells:
            # Hard safety: skip cells that logic proves are mines
            if is_sole_unexplained_mine(fcell):
                self.kb.tell("MINE", fcell)   # record deduction
                continue

            status = self.kb.ask("STATUS", fcell)
            risk = 0.0

            # Penalize suspected mines from ML intel
            if status == "SUSPECTED_MINE":
                risk += self.kb.suspected_mines.get(fcell, 0.7) * 20.0

            # Count unexplained tremors adjacent to this frontier cell
            # A cell adjacent to 2+ unexplained tremors is much more likely to be the mine
            unexplained_tremors = 0
            for obs_pos, obs in self.kb.observations.items():
                if obs["tremor"] and fcell in neighbours(obs_pos):
                    if not any(m in neighbours(obs_pos) for m in self.kb.proven_mines):
                        unexplained_tremors += 1
            risk += unexplained_tremors * 15.0

            # Reject extremely high-risk cells only when other options exist
            # and budget is not critically tight (allow more risk when lots of
            # actions remain, to avoid budget exhaustion from over-caution).
            budget_ratio = actions_left / 100.0
            risk_threshold = 30.0 if budget_ratio > 0.5 else 15.0

            # If agent is currently at an unexplained tremor cell, heavily penalize
            # stepping directly into an unknown neighbour of this current cell
            if current_pos in self.kb.observations and self.kb.observations[current_pos]['tremor']:
                if fcell in neighbours(current_pos) and not any(m in neighbours(current_pos) for m in self.kb.proven_mines):
                    risk += 25.0

            # File cell can never be a mine
            if fcell == target_file and fcell in self.kb.file_candidates:
                risk -= 5.0

            path = self.find_safe_path(current_pos, fcell, extra_allowed={fcell})
            if path and len(path) >= 2:
                dist_curr = len(path) - 1
                dist_t = manhattan(fcell, target_file) if target_file else 0
                entry = (risk, dist_t, dist_curr, path)
                candidate_frontiers_all.append(entry)
                if risk < risk_threshold:
                    candidate_frontiers.append(entry)

        # If agent is walled in at the starting base (only visited MP and its immediate
        # guaranteed neighbours) and EVERY exit has an unexplained tremor, it is suicidal
        # to advance. Abort to MP and stay alive.
        is_trapped_at_base = len(self.kb.visited) <= 3 and all(
            any(self.kb.observations[op]['tremor'] and f in neighbours(op) and not any(m in neighbours(op) for m in self.kb.proven_mines)
                for op in self.kb.observations)
            for f in frontier_cells
        )

        if is_trapped_at_base:
            if current_pos == MP:
                return ('EXTRACT',)
            if path_home and len(path_home) >= 2:
                return cell_to_action(current_pos, path_home[1])
            return ('EXTRACT',)

        # Normal operation: prefer low-risk frontiers, fall back to least-risk if needed
        pool = candidate_frontiers
        if not pool and candidate_frontiers_all:
            candidate_frontiers_all.sort(key=lambda x: (x[0], x[1], x[2]))
            pool = candidate_frontiers_all

        if pool:
            pool.sort(key=lambda x: (x[0], x[1], x[2]))
            best_path = pool[0][3]
            return cell_to_action(current_pos, best_path[1])

        # No safe frontier available and no file → hold at / return to MP
        if current_pos == MP:
            return ("EXTRACT",)   # mission abort: stay alive at MP
        if path_home and len(path_home) >= 2:
            return cell_to_action(current_pos, path_home[1])

        return ("EXTRACT",)
