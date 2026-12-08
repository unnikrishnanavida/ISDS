from __future__ import annotations

import copy
from functools import lru_cache
from heapq import heappush, heappushpop
from typing import Callable, List, Optional, Tuple

try:
    from extratools.dicttools import nextentries
except ImportError:
    def nextentries(db, matches):
        occurs = {}
        for seq_idx, end_pos in matches:
            start = end_pos + 1
            seq = db[seq_idx]
            for pos in range(start, len(seq)):
                item = seq[pos]
                occurs.setdefault(item, []).append((seq_idx, pos))
        return occurs

from .rule import Rule
from .utils import is_subseq


class DPMinier:
    """Top-k discriminative pattern miner with deterministic ordering and support caching."""
    defaultkey = staticmethod(lambda patt, matches: len(matches))

    def __init__(self, p_db, n_db, label):
        self.p_db = p_db
        self.n_db = n_db
        self.len_p = len(p_db)
        self.len_n = len(n_db)
        self.label = label
        self.minlen, self.maxlen = 1, 1000
        self._results = []
        self._support_cache = {}

    def topk(self, k, db, key=None, bound=None, filter=None, callback=None):
        key = key or self.defaultkey
        bound = bound or key
        results = []

        def canpass(sup):
            return len(results) == k and sup <= results[0][0]

        def verify(patt, matches):
            sup = key(patt, matches)
            if canpass(sup):
                return
            if filter is None or filter(patt, matches):
                item = (sup, tuple(patt), matches)
                if len(results) < k:
                    heappush(results, item)
                else:
                    heappushpop(results, item)

        def topk_rec(patt, matches):
            if len(patt) >= self.minlen:
                verify(patt, matches)
                if len(patt) == self.maxlen:
                    return
            occurs = nextentries(db, matches)
            ordered = sorted(occurs.items(), key=lambda x: (-key(patt + [x[0]], x[1]), x[0]))
            for newitem, newmatches in ordered:
                newpatt = patt + [newitem]
                if canpass(bound(newpatt, newmatches)):
                    break
                topk_rec(newpatt, newmatches)

        topk_rec([], [(i, -1) for i in range(len(db))])
        results.sort(key=lambda x: (-x[0], x[1]))
        output = [(sup / len(db), list(patt)) for sup, patt, _ in results] if db else []
        if callback:
            for _, patt, matches in results:
                callback(list(patt), matches)
            return None
        return output

    def _cover(self, pattern, db):
        key = (tuple(pattern), id(db))
        cached = self._support_cache.get(key)
        if cached is not None:
            return cached
        cover = {idx for idx, seq in enumerate(db) if is_subseq(pattern, seq)}
        self._support_cache[key] = cover
        return cover

    def _support(self, pattern, db):
        return len(self._cover(pattern, db)) / len(db) if db else 0.0

    def run(self, k, max_rule, key=None, bound=None, filter=None, callback=None):
        self._results = []
        fw_p_db = copy.deepcopy(self.p_db)
        while fw_p_db and len(self._results) <= max_rule:
            patterns = self.topk(k, fw_p_db, key, bound, filter, callback)
            if not patterns:
                break
            candidates = []
            for pos_sup, pattern in patterns:
                neg_sup = self._support(pattern, self.n_db)
                rr = float("inf") if neg_sup == 0 else pos_sup / neg_sup
                candidates.append((rr, pattern, pos_sup, neg_sup))
            candidates.sort(key=lambda x: (-x[0], -x[2], x[3], tuple(x[1])))
            best = candidates[0]
            if best[0] <= 1:
                break
            cover = self._cover(best[1], fw_p_db)
            for idx in sorted(cover, reverse=True):
                del fw_p_db[idx]
            pos_covers = self._cover(best[1], self.p_db)
            neg_covers = self._cover(best[1], self.n_db)
            self._results.append(Rule(best[1], pos_covers, neg_covers, self.len_p, self.len_n, self.label))
        return self._results
