"""Multi-objective rule-set fitness (Phase 7).

Conceptual fitness (configurable):
    Fitness = alpha*MCC + beta*Coverage + gamma*Confidence
              - lambda_c*Complexity - mu*Redundancy

Defaults collapse to the original objective (MCC + LAMBDA*(size+length)) so the
baseline behaviour is preserved exactly when the extra terms are left at 0.
"""
from __future__ import annotations

import math
from typing import Callable, Iterable, List, Sequence

from .GLOBAL_VAR import LAMBDA

try:
    from .rule import _safe_mcc
except ImportError:  # fallback if importing standalone
    def _safe_mcc(tp, tn, fp, fn):
        denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return (tp * tn - fp * fn) / denom if denom else 0.0


def _rule_confidences(sub_rules):
    return [getattr(r, "precision", 0.0) for r in sub_rules]


def make_objective(
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
    gamma: float = 0.0,
    lambda_c: float = LAMBDA,
    mu: float = 0.0,
    include_coverage: bool = False,
) -> Callable:
    """Build a fitness function with signature (particles, rules, max_rule_len).

    - alpha        weight of MCC
    - beta         weight of positive-class coverage (fraction of the pos class covered)
    - gamma        weight of average rule confidence
    - lambda_c     weight of complexity penalty (rule count + length)
    - mu           weight of redundancy penalty (duplicate patterns)
    - include_coverage: also reward negative-class *non*-coverage (specificity)
    """
    def fitness(particles: Iterable[Iterable[int]], rules, max_rule_len):
        values = []
        for particle in particles:
            sub_rules = [rules[i] for i in particle]
            values.append(_score(
                sub_rules, len(rules), max_rule_len,
                alpha=alpha, beta=beta, gamma=gamma,
                lambda_c=lambda_c, mu=mu,
                include_coverage=include_coverage,
            ))
        return values
    return fitness


def _score(sub_rules, rules_size, max_rule_len, *,
           alpha=1.0, beta=0.0, gamma=0.0, lambda_c=LAMBDA, mu=0.0,
           include_coverage=False):
    if not sub_rules or rules_size <= 0 or max_rule_len <= 0:
        return 0.0
    size_term = 1 - len(sub_rules) / rules_size
    sum_len = sum(len(r.pattern) for r in sub_rules)
    len_term = 1 - sum_len / (len(sub_rules) * max_rule_len)
    pos_class = sub_rules[0].pos_class_size
    neg_class = sub_rules[0].neg_class_size
    pos_set, neg_set = set(), set()
    for r in sub_rules:
        pos_set.update(r.pos_cover_set)
        neg_set.update(r.neg_cover_set)
    tp, fp = len(pos_set), len(neg_set)
    tn = max(0, neg_class - fp)
    fn = max(0, pos_class - tp)
    mcc = _safe_mcc(tp, tn, fp, fn)

    coverage_term = 0.0
    if beta:
        coverage_term = (tp / pos_class) if pos_class else 0.0

    specificity_term = 0.0
    if include_coverage:
        specificity_term = (tn / neg_class) if neg_class else 0.0

    confidence_term = 0.0
    if gamma:
        confidence_term = float(sum(_rule_confidences(sub_rules))) / len(sub_rules)

    redundancy_term = 0.0
    if mu:
        seen = set()
        dup = 0
        for r in sub_rules:
            key = (str(r.label), tuple(r.pattern))
            if key in seen:
                dup += 1
            seen.add(key)
        redundancy_term = dup / len(sub_rules) if sub_rules else 0.0

    return (alpha * mcc
            + beta * coverage_term
            + gamma * confidence_term
            + lambda_c * (size_term + len_term)
            + specificity_term
            - mu * redundancy_term)


def default_fitness(particles, rules, max_rule_len):
    """Exact original objective (MCC + LAMBDA * (size + length))."""
    return make_objective(alpha=1.0, beta=0.0, gamma=0.0,
                          lambda_c=LAMBDA, mu=0.0)(particles, rules, max_rule_len)