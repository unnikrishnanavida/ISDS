"""Scalability analysis (Phase 18).

Subsamples the dataset by fraction and measures runtime / memory proxy /
metrics, so dataset-size behaviour is evidenced rather than assumed.
"""
from __future__ import annotations

from typing import Any, Dict, List

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def run_scale_cli(args) -> None:
    import random
    from isdsx.core.configuration import load_config
    from isdsx.cli import _activate_package, _record
    from isdsx.engine import load_encoded
    from isdsx.evaluation.reproducibility import set_seed

    _activate_package(getattr(args, "candidate", False))
    config = load_config(args.config)
    seed = int(config["experiment"]["seed"])
    set_seed(seed)

    db, labels, itemset = load_encoded(config["data"]["filepath"])
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []

    from isdsx.engine import run_pipeline
    # Run the full pipeline once at each requested dataset fraction by writing
    # a temporary subsampled dataset (keeps evaluation identical).
    tmp_dir = ROOT / "results" / "tmp_scale"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for frac in sorted(args.fractions):
        n = max(100, int(len(db) * frac))
        idx = rng.sample(range(len(db)), n)
        sub_db = [db[i] for i in idx]
        sub_labels = [labels[i] for i in idx]
        path = tmp_dir / f"scale_{frac}.txt"
        with path.open("w", encoding="utf-8") as fh:
            for seq, lab in zip(sub_db, sub_labels):
                fh.write(f"{lab}\t{' '.join(map(str, seq))}\n")
        res = run_pipeline(
            data_path=path, legacy=True, seed=seed,
            test_size=float(config["data"]["test_size"]),
            k=int(config["mining"]["k"]), max_rule=int(config["mining"]["max_rule"]),
            particles=int(config["optimization"]["particles"]),
            max_iter=int(config["optimization"]["max_iter"]),
            c1=1.0, c2=1.0, c3=1.0, c4=1.0, workers=1, quiet=True)
        m = res["metrics"]
        rows.append({"fraction": frac, "samples": n, **m})
        path.unlink(missing_ok=True)

    payload = {"experiment": "scale", "seed": seed, "rows": rows}
    path = _record("scale", payload, subdir="scale")
    print(f"{'frac':>6}{'samples':>9}{'acc':>8}{'f1':>8}{'rules':>7}"
          f"{'rt(s)':>9}")
    for r in rows:
        print(f"{r['fraction']:>6.2f}{r['samples']:>9d}{r['accuracy']:>8.4f}"
              f"{r['f1_macro']:>8.4f}{r['rule_count']:>7d}"
              f"{r['runtime_total']:>9.1f}")
    print(f"saved: {path}")