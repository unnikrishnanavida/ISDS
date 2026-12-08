"""Interpretable decision-set predictor (Abstract alignment Phases 6-7).

Pipeline:
    input sequence
      -> rule matching (ordinary LCS or TF-IDF Weighted LCS)
      -> per-rule score
      -> class-wise aggregation (best score over the class's rules)
      -> winning class -> prediction

This is the PURE decision-set (rule-only, interpretable) classifier. Supply a
WeightedLCS matcher to route all rule matching through the TF-IDF weighted
scorer — the same scorer used by SBPSO fitness so training and inference agree.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional


class DecisionSet:
    """Decision-set classifier built from per-class ISDS(-X) rules."""

    def __init__(self, rules, label_set, matcher=None):
        self.rules = list(rules)
        self.label_set = list(label_set)
        self.matcher = matcher  # optional WeightedLCS instance
        self._by_label: Dict[str, list] = {}
        for r in self.rules:
            self._by_label.setdefault(str(r.label), []).append(r)

    def _score_rule(self, seq, rule, best):
        precision = float(getattr(rule, "precision", 0.0))
        if self.matcher is not None:
            return self.matcher.score(seq, rule.pattern, precision, best)
        from isdsx.core.utils import LCS
        return LCS(seq, rule.pattern, precision, best)

    def class_scores(self, seq) -> Dict[str, float]:
        scores = {}
        for lab in self.label_set:
            best = 0.0
            for r in self._by_label.get(lab, []):
                s = self._score_rule(seq, r, best)
                if s > best:
                    best = s
            scores[lab] = best
        return scores

    def predict_one(self, seq):
        scores = self.class_scores(seq)
        return max(scores, key=lambda k: (scores[k], -len(k)))

    def predict(self, seqs):
        return [self.predict_one(s) for s in seqs]

    def explain(self, seq, top_n: int = 5) -> Dict[str, Any]:
        """Explain a single prediction with rule-level evidence (Phase 17)."""
        rows = []
        for r in self.rules:
            precision = float(getattr(r, "precision", 0.0))
            if self.matcher is not None:
                detail = self.matcher.detail(seq, r.pattern, precision)
                rows.append({
                    "label": str(r.label), "pattern": list(r.pattern),
                    "precision": precision,
                    "weighted_lcs_score": detail["normalized_score"],
                    "matched_weight": detail["matched_weight"],
                    "matched_tokens": detail["matched_tokens"],
                    "token_weights": detail["token_weights"],
                })
            else:
                from isdsx.core.utils import LCS
                score = LCS(seq, r.pattern, precision, 0.0)
                rows.append({"label": str(r.label), "pattern": list(r.pattern),
                             "precision": precision,
                             "weighted_lcs_score": float(score),
                             "matched_tokens": []})
            rows[-1]["pattern"] = list(r.pattern)
        rows.sort(key=lambda x: -x["weighted_lcs_score"])
        pred = self.predict_one(seq)
        return {"prediction": pred,
                "activated_rules": rows[:top_n],
                "winning_class": pred}