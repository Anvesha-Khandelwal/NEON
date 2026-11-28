"""
inference.py – Logical Reasoning Engine for Operation DEAD DROP
================================================================
Level 1 – Propositional / constraint propagation (InferenceEngine)
Level 2 – First-Order Logic: Horn clauses, unification, forward and
           backward chaining, proof generation (FOLEngine)

No z3, pysat, sympy.logic, or pyDatalog used.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
from knowledge_base import KnowledgeBase, neighbours, manhattan, SIZE, SAFE, MINE, UNKNOWN


# =============================================================================
# LEVEL 1 – PROPOSITIONAL CONSTRAINT PROPAGATION
# =============================================================================

class InferenceEngine:
    """
    Deductive inference on the KnowledgeBase using sensor rules.

    Rules:
      R1  ¬Tremor(P) → ∀n ∈ Nbrs(P): Safe(n)
      R2  Tremor(P) ∧ |{n ∈ Nbrs(P) : ¬Safe(n)}| = 1 ∧ |Mines(Nbrs(P))| = 0
            → Mine(last_unknown_nbr)
      R3  Signal = STRONG at P → File ∈ Nbrs(P)
      R4  Signal = WEAK at P   → File at Manhattan dist 2 from P
      R5  Signal = NONE at P ∧ ¬has_file → File ∉ Manhattan{1,2}(P)
      R6  Mine(x) → ¬File(x)
      R7  Visited(x) ∧ result ≠ FOUND_FILE → ¬File(x)
      R8  |ConfirmedMines| = 5 → all remaining cells are Safe
    """

    def __init__(self, kb: KnowledgeBase):
        self.kb = kb

    def infer(self) -> int:
        """
        Run all rules to fixpoint.
        Returns the total number of new facts derived.
        """
        total = 0
        changed = True
        while changed:
            changed = False
            n = self._run_once()
            total += n
            if n > 0:
                changed = True
        return total

    def _run_once(self) -> int:
        new = 0
        new += self._rule_tremor()
        new += self._rule_signal()
        new += self._rule_mutex()
        new += self._rule_max_mines()
        return new

    # ── R1 / R2 – Tremor ──────────────────────────────────────────────────────

    def _rule_tremor(self) -> int:
        new = 0
        for pos, obs in list(self.kb.observations.items()):
            nbrs = neighbours(pos)
            tremor = obs["tremor"]
            if not tremor:
                # R1: all neighbours safe
                for n in nbrs:
                    if self.kb.ask("STATUS", n) != SAFE:
                        self.kb.tell("SAFE", n)
                        new += 1
            else:
                # R2: if only one unknown neighbour remains and no mine yet known
                mine_nbrs    = [n for n in nbrs if self.kb.ask("IS_MINE", n)]
                non_safe     = [n for n in nbrs if self.kb.ask("STATUS", n) != SAFE]
                if not mine_nbrs and len(non_safe) == 1:
                    cell = non_safe[0]
                    if not self.kb.ask("IS_MINE", cell):
                        self.kb.tell("MINE", cell)
                        new += 1
        return new

    # ── R3-R5 – Signal ────────────────────────────────────────────────────────

    def _rule_signal(self) -> int:
        new = 0
        if self.kb.has_file:
            return 0
        for pos, obs in list(self.kb.observations.items()):
            sig = obs["signal"]
            if sig == "STRONG":
                strong_cands = set(neighbours(pos))
                before = len(self.kb.file_candidates)
                self.kb.file_candidates &= strong_cands
                if len(self.kb.file_candidates) < before:
                    new += 1
            elif sig == "WEAK":
                weak_cands = {
                    (r, c)
                    for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)
                    if manhattan(pos, (r, c)) == 2
                }
                before = len(self.kb.file_candidates)
                self.kb.file_candidates &= weak_cands
                if len(self.kb.file_candidates) < before:
                    new += 1
            elif sig == "NONE":
                close = {
                    (r, c)
                    for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)
                    if manhattan(pos, (r, c)) <= 2
                }
                before = len(self.kb.file_candidates)
                self.kb.file_candidates -= close
                if len(self.kb.file_candidates) < before:
                    new += 1
        return new

    # ── R6-R7 – Mutex / visited ───────────────────────────────────────────────

    def _rule_mutex(self) -> int:
        new = 0
        # R6: mine cells cannot hold the file
        for mine_cell in self.kb.proven_mines:
            if mine_cell in self.kb.file_candidates:
                self.kb.tell("PRUNE_FILE_CANDIDATE", mine_cell)
                new += 1
        # R7: visited cells where file was not found
        for cell in self.kb.visited:
            if cell in self.kb.file_candidates and not (
                self.kb.has_file and self.kb.file_location == cell
            ):
                self.kb.tell("PRUNE_FILE_CANDIDATE", cell)
                new += 1
        return new

    # ── R8 – Max mines ────────────────────────────────────────────────────────

    def _rule_max_mines(self) -> int:
        new = 0
        if len(self.kb.proven_mines) >= 5:
            for r in range(1, SIZE + 1):
                for c in range(1, SIZE + 1):
                    cell = (r, c)
                    if cell not in self.kb.proven_mines and self.kb.ask("STATUS", cell) != SAFE:
                        self.kb.tell("SAFE", cell)
                        new += 1
        return new


# =============================================================================
# LEVEL 2 – FIRST-ORDER LOGIC ENGINE
# =============================================================================
# Horn clause format:
#   {"head": predicate_name, "args": [arg, ...], "body": [{"pred": p, "args": [...]}]}
# Variables start with an uppercase letter.
# Constants are lowercase strings or tuples.

Subst = Dict[str, Any]


def is_variable(term: Any) -> bool:
    return isinstance(term, str) and len(term) > 0 and term[0].isupper()


def unify(x: Any, y: Any, subst: Subst) -> Optional[Subst]:
    """Robinson unification. Returns updated subst or None on failure."""
    if subst is None:
        return None
    if x == y:
        return subst
    if is_variable(x):
        return _bind(x, y, subst)
    if is_variable(y):
        return _bind(y, x, subst)
    if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
        if len(x) != len(y):
            return None
        for xi, yi in zip(x, y):
            subst = unify(xi, yi, subst)
            if subst is None:
                return None
        return subst
    return None


def _bind(var: str, val: Any, subst: Subst) -> Optional[Subst]:
    if var in subst:
        return unify(subst[var], val, subst)
    if is_variable(val) and val in subst:
        return unify(var, subst[val], subst)
    if _occurs(var, val, subst):
        return None
    s = dict(subst)
    s[var] = val
    return s


def _occurs(var: str, term: Any, subst: Subst) -> bool:
    if var == term:
        return True
    if is_variable(term) and term in subst:
        return _occurs(var, subst[term], subst)
    if isinstance(term, (list, tuple)):
        return any(_occurs(var, t, subst) for t in term)
    return False


def apply_subst(term: Any, subst: Subst) -> Any:
    if isinstance(term, str):
        if is_variable(term) and term in subst:
            return apply_subst(subst[term], subst)
        return term
    if isinstance(term, (list, tuple)):
        return type(term)(apply_subst(t, subst) for t in term)
    return term


class FOLEngine:
    """
    First-Order Logic engine for DEAD DROP domain.

    Domain clauses (Horn):
      Safe(?X)        :- Visited(?X), NotMine(?X)
      Dangerous(?X)   :- Mine(?X)
      FileCandidate(?X) :- NotMine(?X), NotVisited(?X)
      Retrievable(?X) :- FileCandidate(?X), Safe(?X)
    """

    def __init__(self, kb: KnowledgeBase) -> None:
        self.kb = kb
        self.clauses: List[dict] = self._domain_clauses()
        self.derived: List[dict] = []

    def _domain_clauses(self) -> List[dict]:
        return [
            {
                "head": "Safe", "args": ["X"],
                "body": [{"pred": "Visited", "args": ["X"]},
                         {"pred": "NotMine",  "args": ["X"]}]
            },
            {
                "head": "Dangerous", "args": ["X"],
                "body": [{"pred": "Mine", "args": ["X"]}]
            },
            {
                "head": "FileCandidate", "args": ["X"],
                "body": [{"pred": "NotMine",    "args": ["X"]},
                         {"pred": "NotVisited", "args": ["X"]}]
            },
            {
                "head": "Retrievable", "args": ["X"],
                "body": [{"pred": "FileCandidate", "args": ["X"]},
                         {"pred": "Safe",          "args": ["X"]}]
            },
        ]

    def _ground_facts(self) -> List[dict]:
        facts = []
        for cell in self.kb.visited:
            facts.append({"pred": "Visited",    "args": [cell]})
        for cell in self.kb.proven_mines:
            facts.append({"pred": "Mine",       "args": [cell]})
            facts.append({"pred": "Dangerous",  "args": [cell]})
        for cell in self.kb.proven_safe:
            facts.append({"pred": "Safe",       "args": [cell]})
            facts.append({"pred": "NotMine",    "args": [cell]})
        all_cells = [(r, c) for r in range(1, SIZE+1) for c in range(1, SIZE+1)]
        for cell in all_cells:
            if cell not in self.kb.visited:
                facts.append({"pred": "NotVisited", "args": [cell]})
        for cell in self.kb.file_candidates:
            facts.append({"pred": "FileCandidate", "args": [cell]})
        return facts

    # ── Forward chaining ──────────────────────────────────────────────────────

    def forward_chain(self) -> Tuple[List[dict], List[str]]:
        """Derive all consequences. Returns (new_facts, proof_trace)."""
        facts    = self._ground_facts()
        known    = {self._key(f) for f in facts}
        derived  = []
        proof    = []
        changed  = True
        while changed:
            changed = False
            for clause in self.clauses:
                for subst in self._match_body(clause["body"], facts):
                    head = {
                        "pred": clause["head"],
                        "args": [apply_subst(a, subst) for a in clause["args"]]
                    }
                    k = self._key(head)
                    if k not in known:
                        known.add(k)
                        derived.append(head)
                        facts.append(head)
                        proof.append(
                            f"{clause['head']}({head['args']}) ← "
                            + ", ".join(f"{b['pred']}({b['args']})" for b in clause["body"])
                        )
                        changed = True
        self.derived = derived
        return derived, proof

    # ── Backward chaining ─────────────────────────────────────────────────────

    def backward_chain(self, pred: str, args: List[Any]) -> Tuple[bool, List[str], Subst]:
        """Prove pred(args). Returns (success, proof_trace, substitution)."""
        facts = self._ground_facts()
        proof: List[str] = []
        result = self._bc_or({"pred": pred, "args": args}, facts, {}, proof, 0)
        if result is not None:
            return True, proof, result
        return False, proof, {}

    def _bc_or(self, goal, facts, subst, proof, depth):
        if depth > 15:
            return None
        indent = "  " * depth
        # Try facts first
        for f in facts:
            if f["pred"] == goal["pred"]:
                s = unify(goal["args"], f["args"], subst)
                if s is not None:
                    proof.append(f"{indent}FACT: {f['pred']}({f['args']})")
                    return s
        # Try clauses
        for clause in self.clauses:
            if clause["head"] != goal["pred"]:
                continue
            renamed = self._rename(clause, depth)
            s = unify(goal["args"], renamed["args"], subst)
            if s is None:
                continue
            proof.append(f"{indent}RULE: {renamed['head']}({renamed['args']}) ← body")
            s2 = self._bc_and(renamed["body"], facts, s, proof, depth + 1)
            if s2 is not None:
                return s2
        return None

    def _bc_and(self, goals, facts, subst, proof, depth):
        if not goals:
            return subst
        first, *rest = goals
        g = {"pred": first["pred"], "args": [apply_subst(a, subst) for a in first["args"]]}
        s = self._bc_or(g, facts, subst, proof, depth)
        if s is None:
            return None
        return self._bc_and(rest, facts, s, proof, depth)

    def _rename(self, clause: dict, suffix: int) -> dict:
        def r(term):
            if isinstance(term, str) and is_variable(term):
                return f"{term}_{suffix}"
            if isinstance(term, (list, tuple)):
                return type(term)(r(t) for t in term)
            return term
        return {
            "head": clause["head"],
            "args": [r(a) for a in clause["args"]],
            "body": [{"pred": b["pred"], "args": [r(a) for a in b["args"]]}
                     for b in clause["body"]],
        }

    # ── Queries ───────────────────────────────────────────────────────────────

    def query_safe(self, cell) -> Tuple[bool, List[str]]:
        ok, proof, _ = self.backward_chain("Safe", [cell])
        return ok, proof

    def query_dangerous(self, cell) -> Tuple[bool, List[str]]:
        ok, proof, _ = self.backward_chain("Dangerous", [cell])
        return ok, proof

    def query_retrievable(self) -> Tuple[bool, List[str]]:
        """Check if any cell is both a FileCandidate and Safe."""
        _, proof = self.forward_chain()
        for f in self.derived:
            if f["pred"] == "Retrievable":
                return True, proof + [f"Retrievable({f['args']})"]
        return False, proof

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _match_body(self, body: List[dict], known: List[dict]) -> List[Subst]:
        results: List[Subst] = [{}]
        for literal in body:
            new_results: List[Subst] = []
            for subst in results:
                for fact in known:
                    if fact["pred"] == literal["pred"]:
                        s = unify(
                            [apply_subst(a, subst) for a in literal["args"]],
                            fact["args"],
                            subst
                        )
                        if s is not None:
                            new_results.append(s)
            results = new_results
            if not results:
                break
        return results

    @staticmethod
    def _key(fact: dict) -> str:
        return f"{fact['pred']}|{fact['args']}"
