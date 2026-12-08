from __future__ import annotations

import hashlib
from concurrent.futures import ProcessPoolExecutor

from .dpminer import DPMinier
from .rule import fitness_function
from .sbpso import SBPSO
from .utils import datainput, split_by_label, test_rules


def _stable_seed(base_seed, label):
    digest = hashlib.sha256(f"{base_seed}:{label}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**32 - 1)


def task(args):
    (label, seqs, labels, k, max_rule, particles, max_iter,
     c1, c2, c3, c4, seed, early_stop_patience, adaptive) = args
    obj_seqs, other_seqs = split_by_label(seqs, labels, label)
    miner = DPMinier(obj_seqs, other_seqs, label)
    rules = miner.run(k, max_rule)
    if len(rules) < 2:
        return rules
    sso = SBPSO(
        particles, rules, fitness_function,
        max_iter=max_iter, c_1=c1, c_2=c2, c_3=c3, c_4=c4,
        seed=seed, early_stop_patience=early_stop_patience, adaptive=adaptive,
    )
    best, _ = sso.run()
    return [rules[i] for i in sorted(best)]


def fit(seqs, labels, k=700, max_rule=20, particles=None, max_iter=100,
        c1=1, c2=1, c3=1, c4=1, seed=42, workers=1,
        early_stop_patience=0, adaptive=False):
    """Train decision-set rules with deterministic label ordering.

    workers=1 is the reproducible default. Parallel execution preserves label
    order with executor.map; callers should still validate cross-process
    determinism on their target environment before scientific use.
    """
    label_set = sorted(set(labels))
    particle_count = particles if particles is not None else 20
    args = [
        (label, seqs, labels, k, max_rule, particle_count, max_iter,
         c1, c2, c3, c4, _stable_seed(seed, label), early_stop_patience, adaptive)
        for label in label_set
    ]
    if workers and workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            grouped = list(executor.map(task, args))
    else:
        grouped = [task(item) for item in args]
    rules = []
    for group in grouped:
        rules.extend(group)
    return rules


def fit_ex(seqs, labels, k=700, max_rule=20, max_iter=100,
           c1=1, c2=1, c3=1, c4=1, seed=42, workers=1,
           early_stop_patience=0, adaptive=False,
           objective=None, use_local_search=False, local_rounds=20,
           tcalls: dict | None = None, particles=20):
    """Extended training used by the ISDS-X experiment runners.

    - objective: optional fitness callable signature
      (particles, rules, max_rule_len). Defaults to the original objective.
    - use_local_search: after SBPSO, refine the selected rule set with the
      hill-climber from .localsearch (Phase 9).
        - particles: number of SBPSO particles per class.
    """
    from .localsearch import local_search

    label_set = sorted(set(labels))
    all_rules = []
    for label in label_set:
        obj_seqs, other_seqs = split_by_label(seqs, labels, label)
        miner = DPMinier(obj_seqs, other_seqs, label)
        rules = miner.run(k, max_rule)
        if len(rules) < 2:
            all_rules.extend(rules)
            continue
        if objective is None:
            from .rule import fitness_function as fitness_fn
            max_rl = max(len(r.pattern) for r in rules)
        else:
            fitness_fn = objective
            max_rl = max(len(r.pattern) for r in rules)
        sso = SBPSO(particles, rules, fitness_fn,
                    max_iter=max_iter, c_1=c1, c_2=c2, c_3=c3, c_4=c4,
                    seed=_stable_seed(seed, label),
                    early_stop_patience=early_stop_patience,
                    adaptive=adaptive)
        best, _ = sso.run()
        if use_local_search:
            best = local_search(set(best), rules, fitness_fn, max_rl,
                                max_rounds=local_rounds)
        all_rules.extend(rules[i] for i in sorted(best))
    return all_rules


if __name__ == '__main__':
    filename = '../dataset/activity.txt'
    db, labels, _, _ = datainput(filename)
    rules = fit(db, labels)
    for rule in rules:
        print(f'if {rule.pattern} in seq. then {rule.label}')
