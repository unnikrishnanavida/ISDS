"""Feature-selection analysis CLI (Phase 8).

Runs token-level mutual information, reports top tokens, filters the sequences,
and compares full-alphabet vs filtered pipelines at equal evaluation.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List

from isdsx.core.configuration import load_config
from isdsx.evaluation.metrics import summarize

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def run_features_cli(args) -> None:
    from sklearn.model_selection import train_test_split
    from isdsx.evaluation.reproducibility import set_seed
    from isdsx.engine import load_encoded
    from isdsx.featureselection import (token_mutual_information, select_tokens,
                                        filter_sequences)
    from isdsx.cli import _activate_package, _record

    _activate_package(getattr(args, "candidate", False))
    config = load_config(ROOT / "configs" / "baseline.yaml")
    seed = int(config["experiment"]["seed"])
    set_seed(seed)

    db, labels, itemset = load_encoded(config["data"]["filepath"])
    mi = token_mutual_information(db, labels)
    kept, _ = select_tokens(db, labels, top_k=args.top_k, min_mi=args.min_mi)

    from isdsx.engine import run_pipeline
    base = run_pipeline(
        data_path=config["data"]["filepath"], legacy=True,
        seed=seed, test_size=float(config["data"]["test_size"]),
        k=int(config["mining"]["k"]), max_rule=int(config["mining"]["max_rule"]),
        particles=int(config["optimization"]["particles"]),
        max_iter=int(config["optimization"]["max_iter"]),
        c1=1.0, c2=1.0, c3=1.0, c4=1.0, workers=1, quiet=True)

    # Filtered pipeline: write a temp dataset with dropped tokens and re-run.
    filtered = filter_sequences(db, kept)
    tmp = ROOT / "results" / "tmp_filtered_dataset.txt"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    with tmp.open("w", encoding="utf-8") as fh:
        for seq, label in zip(filtered, labels):
            if not seq:
                seq_str = "0"  # placeholder for an emptied sequence
            else:
                seq_str = " ".join(map(str, seq))
            fh.write(f"{label}\t{seq_str}\n")
    filtered_res = run_pipeline(
        data_path=tmp, legacy=True, seed=seed,
        test_size=float(config["data"]["test_size"]),
        k=int(config["mining"]["k"]), max_rule=int(config["mining"]["max_rule"]),
        particles=int(config["optimization"]["particles"]),
        max_iter=int(config["optimization"]["max_iter"]),
        c1=1.0, c2=1.0, c3=1.0, c4=1.0, workers=1, quiet=True)
    tmp.unlink(missing_ok=True)

    ranked_mi = sorted(mi.items(), key=lambda kv: (-kv[1], kv[0]))
    payload = {
        "experiment": "features", "seed": seed,
        "total_tokens": len(mi), "kept_tokens": len(kept),
        "top_tokens": [(str(k), float(v)) for k, v in ranked_mi[:20]],
        "full_alphabet": base["metrics"],
        "filtered_alphabet": filtered_res["metrics"],
    }
    path = _record("features", payload, subdir="features")
    m0, m1 = base["metrics"], filtered_res["metrics"]
    print(f"tokens: {len(mi)} -> kept {len(kept)}")
    print(f"{'pipeline':<16}{'acc':>8}{'f1':>8}{'mcc':>8}{'rules':>7}"
          f"{'avg_len':>8}")
    print(f"{'full':<16}{m0['accuracy']:>8.4f}{m0['f1_macro']:>8.4f}"
          f"{m0['mcc']:>8.4f}{m0['rule_count']:>7d}{m0['average_rule_length']:>8.3f}")
    print(f"{'filtered':<16}{m1['accuracy']:>8.4f}{m1['f1_macro']:>8.4f}"
          f"{m1['mcc']:>8.4f}{m1['rule_count']:>7d}{m1['average_rule_length']:>8.3f}")
    print(f"saved: {path}")