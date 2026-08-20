from __future__ import annotations

import math
import random

from ISDS.rule import Rule, get_obj_funtion
from ISDS.sbpso import SBPSO
from ISDS.utils import LCS, hunt_szymanski, predict_seq


def _dummy_rules():
    return [
        Rule([1, 2], {0, 1}, {2}, 2, 2, "A"),
        Rule([2, 3], {2, 3}, {0}, 2, 2, "B"),
    ]


def test_lcs_matches_hunt_szymanski():
    seq = [1, 2, 4, 2, 3, 5]
    pattern = [1, 2, 3]
    assert math.isclose(LCS(seq, pattern, 0.9, 0), hunt_szymanski(seq, pattern, 0.9, 0))


def test_rule_metrics_are_safe_for_zero_denominator():
    rule = Rule([], set(), set(), 0, 0, "A")
    assert rule.precision == 0.0
    assert rule.mcc == 0.0


def test_prediction_is_deterministic_on_ties():
    rules = _dummy_rules()
    assert predict_seq([1, 2, 3], rules, ["A", "B"]) == predict_seq([1, 2, 3], list(reversed(rules)), ["A", "B"])


def test_sbpso_same_seed_same_solution():
    rules = _dummy_rules()

    def fitness(particles, rules, max_rule_len):
        return [float(len(p)) for p in particles]

    a = SBPSO(4, rules, fitness, max_iter=5, seed=123)
    b = SBPSO(4, rules, fitness, max_iter=5, seed=123)
    assert a.run() == b.run()
