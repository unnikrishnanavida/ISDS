"""Unit tests for the ISDS-X multi-objective fitness (Phase 7)."""
from __future__ import annotations

import sys
from pathlib import Path

ISDSX = Path(__file__).resolve().parents[1] / "ISDS_X"
if str(ISDSX) not in sys.path:
    sys.path.insert(0, str(ISDSX))

import pytest

from ISDS.rule import Rule
from ISDS.objectives import default_fitness, make_objective


def _rules():
    return [
        Rule([1, 2], {0, 1}, {2}, 2, 2, "A"),
        Rule([2, 3], {2, 3}, {0}, 2, 2, "B"),
        Rule([4], {0, 1, 2, 3}, set(), 2, 2, "A"),
    ]


def test_multiobjective_collapses_to_default_when_extra_weights_zero():
    rules = _rules()
    particles = [{0}, {0, 1}, {0, 1, 2}]
    default = make_objective(alpha=1.0, beta=0.0, gamma=0.0,
                             lambda_c=0.33, mu=0.0)
    a = default(particles, rules, 2)
    b = default_fitness(particles, rules, 2)
    for x, y in zip(a, b):
        assert abs(x - y) < 1e-9


def test_empty_particle_scores_zero():
    rules = _rules()
    values = make_objective()([set()], rules, 2)
    assert values[0] == 0.0


def test_better_coverage_improves_objective():
    rules = _rules()
    obj = make_objective(alpha=1.0, beta=0.5, gamma=0.0,
                         lambda_c=0.33, mu=0.0)
    low = obj([{0}], rules, 2)[0]      # rule 0 covers {0,1} of class 2
    high = obj([{2}], rules, 2)[0]     # rule 2 covers all four positives
    assert high > low


def test_configured_objective_terms_affect_fitness():
    rules = [
        Rule([1], {0}, {0}, 2, 2, "A"),
        Rule([2, 3], {0, 1}, set(), 2, 2, "A"),
        Rule([1], {0}, {0}, 2, 2, "A"),
    ]
    particles = [{0}, {1}, {0, 2}]

    def score(**weights):
        return make_objective(**weights)(particles, rules, 2)

    assert score(alpha=1, lambda_c=0)[1] > score(alpha=0, lambda_c=0)[1]
    assert score(alpha=0, beta=1, lambda_c=0)[0] < score(
        alpha=0, beta=1, lambda_c=0)[1]
    assert score(alpha=0, gamma=1, lambda_c=0)[0] < score(
        alpha=0, gamma=1, lambda_c=0)[1]
    assert score(alpha=0, lambda_c=1)[0] > score(alpha=0, lambda_c=1)[1]
    assert score(alpha=0, include_coverage=True, lambda_c=0)[0] < score(
        alpha=0, include_coverage=True, lambda_c=0)[1]
    assert score(alpha=0, lambda_c=0, mu=1)[0] > score(
        alpha=0, lambda_c=0, mu=1)[2]


def test_make_objective_returns_float_list():
    rules = _rules()
    values = make_objective()([{0}, {1}], rules, 2)
    assert isinstance(values, list)
    assert all(isinstance(v, float) for v in values)