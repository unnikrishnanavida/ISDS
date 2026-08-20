from __future__ import annotations

import bisect
import math
from collections import defaultdict
from functools import lru_cache
from typing import Iterable, Sequence


def is_subseq(pattern, seq) -> bool:
    """Return True when pattern occurs as an ordered subsequence of seq."""
    if isinstance(seq, int):
        seq = [seq]
    if isinstance(pattern, int):
        pattern = [pattern]
    iterator = iter(seq)
    return all(item in iterator for item in pattern)


def split_by_label(seqs, labels, obj_label):
    obj_seqs, other_seqs = [], []
    for seq, label in zip(seqs, labels):
        (obj_seqs if label == obj_label else other_seqs).append(seq)
    return obj_seqs, other_seqs


def datainput(filepath):
    db, data_label = [], []
    max_sequence_length = 0
    with open(filepath, "r", encoding="utf-8") as file:
        for line_no, line in enumerate(file, 1):
            line = line.strip()
            if not line:
                continue
            temp = line.split("\t", 1)
            if len(temp) != 2:
                raise ValueError(f"Invalid dataset row {line_no}: expected '<label>\\t<sequence>'")
            seq_db = temp[1].split()
            max_sequence_length = max(max_sequence_length, len(seq_db))
            db.append(seq_db)
            data_label.append(str(temp[0]))
    itemset = sorted({item for seq in db for item in seq})
    return db, data_label, itemset, max_sequence_length


def _lcs_length_linear(seq: Sequence, pattern: Sequence) -> int:
    """LCS length using O(min(m,n)) memory instead of an m*n matrix."""
    if len(seq) < len(pattern):
        seq, pattern = pattern, seq
    if not pattern:
        return 0
    previous = [0] * (len(pattern) + 1)
    for a in seq:
        current = [0]
        for j, b in enumerate(pattern, 1):
            if a == b:
                current.append(previous[j - 1] + 1)
            else:
                current.append(max(previous[j], current[-1]))
        previous = current
    return previous[-1]


def LCS(seq, pattern, precision, max_score):
    """Compatibility-preserving LCS scorer with linear auxiliary memory."""
    if precision < max_score or not pattern:
        return 0
    length = _lcs_length_linear(seq, pattern)
    return precision * length / len(pattern)


def hunt_szymanski(seq, pattern, presicion, max_score):
    if presicion < max_score or not pattern:
        return 0
    pos = defaultdict(list)
    for idx, char in enumerate(seq):
        pos[char].append(idx)
    match_positions = []
    for char in pattern:
        if char in pos:
            match_positions.extend(reversed(pos[char]))
    lis = []
    for p in match_positions:
        idx = bisect.bisect_left(lis, p)
        if idx == len(lis):
            lis.append(p)
        else:
            lis[idx] = p
    return presicion * len(lis) / len(pattern)


def predict_seq(seq, rules, labels_set, matcher=LCS):
    """Predict deterministically; ties prefer higher precision then shorter rule."""
    pred_label = labels_set[0] if labels_set else None
    max_score = 0.0
    best_key = (-1.0, -1.0, float("inf"), "")
    match_type = "EXACT"
    for rule in rules:
        score = matcher(seq, rule.pattern, rule.precision, max_score)
        candidate_key = (float(score), float(rule.precision), -len(rule.pattern), str(rule.label))
        if candidate_key > best_key:
            max_score = float(score)
            pred_label = rule.label
            best_key = candidate_key
            match_type = "PARTIAL" if score < rule.precision else "EXACT"
    return pred_label, match_type


def test_rules(rules):
    if not rules:
        return 0.0, 0.0
    pos_size = rules[0].pos_class_size
    neg_size = rules[0].neg_class_size
    pos_cover, neg_cover = set(), set()
    for rule in rules:
        pos_cover.update(rule.pos_cover_set)
        neg_cover.update(rule.neg_cover_set)
    return (len(pos_cover) / pos_size if pos_size else 0.0,
            len(neg_cover) / neg_size if neg_size else 0.0)


def compute_gain_ratio(p, n, P, N):
    def log2(x):
        return math.log2(x) if x > 0 else 0
    total = P + N
    covered = p + n
    rest = total - covered
    if total <= 0:
        return 0.0
    H_total = -(P / total) * log2(P / total) - (N / total) * log2(N / total)
    H1 = -(p / covered) * log2(p / covered) - (n / covered) * log2(n / covered) if covered else 0
    H2 = -((P - p) / rest) * log2((P - p) / rest) - ((N - n) / rest) * log2((N - n) / rest) if rest else 0
    H_after = (covered / total) * H1 + (rest / total) * H2
    ig = H_total - H_after
    si = -(covered / total) * log2(covered / total) - (rest / total) * log2(rest / total) if covered and rest else 0
    return ig / si if si else 0.0


def compute_gini_index(p, n, P, N):
    total = P + N
    if total <= 0:
        return 0.0
    covered = p + n
    rest = total - covered
    def gini(pos, neg):
        size = pos + neg
        if size == 0:
            return 0.0
        pp = pos / size
        pn = neg / size
        return 1 - (pp * pp + pn * pn)
    return (covered / total) * gini(p, n) + (rest / total) * gini(P - p, N - n)


def compute_odds(p, n, P, N, epsilon=1e-6):
    odds_hit = (p + epsilon) / (n + epsilon)
    odds_non_hit = (P - p + epsilon) / (N - n + epsilon)
    return odds_hit / odds_non_hit


def dataFeature(filepath):
    db, data_label, lengths = [], [], []
    with open(filepath, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            temp = line.split("\t", 1)
            seq_db = temp[1].split()
            db.append(seq_db)
            data_label.append(str(temp[0]))
            lengths.append(len(seq_db))
    itemset = sorted({item for sublist in db for item in sublist})
    labels_set = sorted(set(data_label))
    max_len = max(lengths) if lengths else 0
    min_len = min(lengths) if lengths else 0
    avg_len = sum(lengths) / len(lengths) if lengths else 0
    print(f'{filepath} size:{len(db)} e:{len(itemset)} max:{max_len} min:{min_len} avg:{avg_len} C:{len(labels_set)}')
