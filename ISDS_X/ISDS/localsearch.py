"""Local-search refinement hybrid (Phase 9).

A lightweight bit-flip hill climber that refines an SBPSO solution: each rule in
the candidate particle is added/removed if it strictly improves the fitness.
This is the simplest defensible hybrid; it is evaluated independently against
the plain SBPSO baseline before being accepted.
"""
from __future__ import annotations

from typing import Callable, Iterable, List, Set


def local_search(particle: Set[int], rules, fitness_fn: Callable,
                 max_rule_len: int, max_rounds: int = 20) -> Set[int]:
    """Greedy hill climb over rule membership.

    Returns the best particle found (as a set) and its fitness value.
    """
    best = set(particle)
    best_val = _fitness_of(best, rules, fitness_fn, max_rule_len)
    universe = range(len(rules))
    improved = True
    rounds = 0
    while improved and rounds < max_rounds:
        improved = False
        rounds += 1
        current = set(best)
        # Try removals first (complexity penalty can reward shrinking).
        candidates_removal = list(current)
        candidates_removal.sort(key=lambda i: -getattr(rules[i], "precision", 0.0))
        for rule_idx in current:
            trial = set(current)
            trial.discard(rule_idx)
            val = _fitness_of(trial, rules, fitness_fn, max_rule_len)
            if val > best_val + 1e-12:
                best, best_val = trial, val
                improved = True
                break
        current = set(best)
        if not improved:
            # Try additions.
            missing = [i for i in universe if i not in current]
            for rule_idx in missing:
                trial = set(current)
                trial.add(rule_idx)
                val = _fitness_of(trial, rules, fitness_fn, max_rule_len)
                if val > best_val + 1e-12:
                    best, best_val = trial, val
                    improved = True
                    break
    return best


def _fitness_of(particle, rules, fitness_fn, max_rule_len) -> float:
    values = fitness_fn([set(particle)], list(rules), max_rule_len)
    return float(values[0])