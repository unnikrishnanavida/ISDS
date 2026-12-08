from __future__ import annotations

import math
import random
from types import SimpleNamespace

import pytest

from isdsx.core.rule import Rule, get_obj_funtion
from isdsx.core.sbpso import SBPSO
from isdsx.core.utils import LCS, hunt_szymanski, predict_seq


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


def test_sbpso_rejects_nonpositive_particle_count():
    with pytest.raises(ValueError, match="at least one particle"):
        SBPSO(0, _dummy_rules(), lambda particles, rules, length: [])


def test_sbpso_stops_when_configured_patience_is_reached():
    optimizer = SBPSO(
        3, _dummy_rules(), lambda particles, rules, length: [0.0] * len(particles),
        max_iter=10, seed=7, early_stop_patience=1)

    optimizer.run()

    assert optimizer.N == 3
    assert len(optimizer.gbest_value_hist) == 1


def test_training_honors_particle_count_and_default_local_search(monkeypatch):
    import importlib

    train_module = importlib.import_module("isdsx.core.train")
    local_search_module = importlib.import_module("isdsx.core.localsearch")
    observed_particle_counts = []
    observed_local_search_fitness = []

    class FakeMiner:
        def __init__(self, positive, negative, label):
            self.label = label

        def run(self, k, max_rule):
            return [SimpleNamespace(pattern=[1], label=self.label),
                    SimpleNamespace(pattern=[2], label=self.label)]

    class FakeOptimizer:
        def __init__(self, particles_num, rules, fitness_fn, **kwargs):
            observed_particle_counts.append(particles_num)

        def run(self):
            return {0}, 1.0

    def fake_local_search(particle, rules, fitness_fn, max_rule_len,
                          max_rounds=20):
        observed_local_search_fitness.append(fitness_fn)
        return particle

    monkeypatch.setattr(train_module, "DPMinier", FakeMiner)
    monkeypatch.setattr(train_module, "SBPSO", FakeOptimizer)
    monkeypatch.setattr(local_search_module, "local_search", fake_local_search)
    sequences = [[1], [2], [3], [4]]
    labels = ["A", "A", "B", "B"]

    train_module.fit(sequences, labels, particles=3, max_iter=1)
    assert observed_particle_counts == [3, 3]

    observed_particle_counts.clear()
    train_module.fit_ex(sequences, labels, particles=4, max_iter=1,
                        use_local_search=True)
    assert observed_particle_counts == [4, 4]
    assert len(observed_local_search_fitness) == 2
    assert all(callable(fitness_fn) for fitness_fn in observed_local_search_fitness)
