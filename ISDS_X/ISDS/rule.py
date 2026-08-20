from __future__ import annotations

import math
import numpy as np
from .GLOBAL_VAR import LAMBDA


class Rule:
    """Decision-set rule with cached classification statistics."""
    def __init__(self, pattern: list, pos_cover_set: set, neg_cover_set: set,
                 pos_class_size: int, neg_class_size: int, label):
        self.pattern = list(pattern)
        self.pos_cover_set = set(pos_cover_set)
        self.neg_cover_set = set(neg_cover_set)
        self.pos_class_size = int(pos_class_size)
        self.neg_class_size = int(neg_class_size)
        self.label = label
        self._refresh_metrics()

    def _refresh_metrics(self):
        tp = len(self.pos_cover_set)
        fp = len(self.neg_cover_set)
        self.tn = max(0, self.neg_class_size - fp)
        self.fn = max(0, self.pos_class_size - tp)
        self.precision = tp / (tp + fp) if tp + fp else 0.0
        self.recall = tp / (tp + self.fn) if tp + self.fn else 0.0
        self.specificity = self.tn / (self.tn + fp) if self.tn + fp else 0.0
        self.mcc = _safe_mcc(tp, self.tn, fp, self.fn)

    def print_rule(self):
        print(f'{self.pattern},label:{self.label},precision:{self.precision}')
        print(f'pos_cover:{len(self.pos_cover_set)},neg_cover:{len(self.neg_cover_set)}')


def _safe_mcc(tp, tn, fp, fn):
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / denominator if denominator else 0.0


def get_obj_funtion(sub_rules, rules_size, max_rule_len):
    if not sub_rules or rules_size <= 0 or max_rule_len <= 0:
        return 0.0
    size_term = 1 - len(sub_rules) / rules_size
    sum_len = sum(len(rule.pattern) for rule in sub_rules)
    len_term = 1 - sum_len / (len(sub_rules) * max_rule_len)
    pos_class = sub_rules[0].pos_class_size
    neg_class = sub_rules[0].neg_class_size
    pos_set, neg_set = set(), set()
    for rule in sub_rules:
        pos_set.update(rule.pos_cover_set)
        neg_set.update(rule.neg_cover_set)
    tp = len(pos_set)
    tn = max(0, neg_class - len(neg_set))
    fp = len(neg_set)
    fn = max(0, pos_class - len(pos_set))
    mcc = _safe_mcc(tp, tn, fp, fn)
    return float(mcc + LAMBDA * (size_term + len_term))


def fitness_function(particles, rules, max_rule_len):
    cache = {}
    values = []
    for particle in particles:
        key = tuple(sorted(particle))
        if key not in cache:
            cache[key] = get_obj_funtion([rules[idx] for idx in key], len(rules), max_rule_len)
        values.append(cache[key])
    return values
