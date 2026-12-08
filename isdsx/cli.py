"""ISDS-X command-line interface (Phase 26).

    python -m isdsx eval       --config configs/baseline.yaml
    python -m isdsx multiseed  --seeds 42 43 44 --candidate
    python -m isdsx crossval   --folds 5 --candidate
    python -m isdsx robustness --noise 0.05 0.10 0.20
    python -m isdsx ablation / compare / features / profile / scale
    python -m isdsx convergence / durability

--candidate selects the ISDS_X/ISDS package; default is original ISDS.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from isdsx.core.configuration import load_config
from isdsx.evaluation.metrics import summarize

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "baseline.yaml"
RESULTS = ROOT / "results"
ISDSX_PACKAGE = ROOT / "ISDS_X"


def _activate_package(candidate: bool) -> None:
    """Compatibility no-op; baseline/candidate dispatch is explicit now.

    Existing callers may continue passing --candidate. The engine and runners
    select imports directly rather than mutating sys.path or sys.modules.
    """
    return None


def _load_params(config) -> Dict[str, Any]:
    return {
        "k": int(config["mining"]["k"]),
        "max_rule": int(config["mining"]["max_rule"]),
        "particles": int(config["optimization"]["particles"]),
        "max_iter": int(config["optimization"]["max_iter"]),
        "c1": float(config["optimization"]["c1"]),
        "c2": float(config["optimization"]["c2"]),
        "c3": float(config["optimization"]["c3"]),
        "c4": float(config["optimization"]["c4"]),
        "test_size": float(config["data"]["test_size"]),
        "seed": int(config["experiment"]["seed"]),
        "data_path": ROOT / config["data"]["filepath"],
    }


def _record(name: str, payload: Dict[str, Any], subdir: str = "experiments") -> Path:
    from isdsx.experiments.engine import timestamp, git_head, git_dirty

    run_id = timestamp().replace("-", "").replace(":", "")
    enriched = dict(payload)
    enriched.setdefault("run_id", run_id)
    enriched.setdefault("git_commit", git_head())
    enriched.setdefault("git_dirty", git_dirty())
    enriched.setdefault("timestamp", timestamp())

    out_dir = RESULTS / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}_{run_id}.json"
    path.write_text(json.dumps(enriched, indent=2, default=str, sort_keys=True),
                    encoding="utf-8")
    return path
# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def cmd_eval(args) -> None:
    from isdsx.engine import run_pipeline
    _activate_package(args.candidate)
    config = load_config(args.config)
    p = _load_params(config)

    result = run_pipeline(
        data_path=p["data_path"], legacy=not args.candidate,
        seed=p["seed"], test_size=p["test_size"],
        k=p["k"], max_rule=p["max_rule"],
        particles=p["particles"], max_iter=p["max_iter"],
        c1=p["c1"], c2=p["c2"], c3=p["c3"], c4=p["c4"],
        workers=args.workers, noise=getattr(args, "noise", 0.0), quiet=True,
    )
    payload = {"command": "eval", "candidate": bool(args.candidate),
               "seed": p["seed"], "metrics": result["metrics"]}
    path = _record(f"eval_{'candidate' if args.candidate else 'original'}_{p['seed']}",
                   payload, subdir="eval")
    m = result["metrics"]
    print(json.dumps({k: m.get(k) for k in
                      ["accuracy", "f1_macro", "mcc", "runtime_total",
                       "rule_count", "average_rule_length"]}, indent=2))
    print(f"saved: {path}")


def cmd_multiseed(args) -> None:
    from isdsx.engine import run_pipeline
    _activate_package(args.candidate)
    config = load_config(args.config)
    p = _load_params(config)

    records = []
    for seed in args.seeds:
        result = run_pipeline(
            data_path=p["data_path"], legacy=not args.candidate,
            seed=seed, test_size=p["test_size"],
            k=p["k"], max_rule=p["max_rule"],
            particles=p["particles"], max_iter=p["max_iter"],
            c1=p["c1"], c2=p["c2"], c3=p["c3"], c4=p["c4"],
            workers=args.workers, quiet=True)
        rec = {"seed": seed}
        rec.update(result["metrics"])
        records.append(rec)

    fields = ["accuracy", "f1_macro", "mcc", "runtime_total",
              "rule_count", "average_rule_length"]
    summary = {f: summarize(records, f) for f in fields}
    tag = "candidate" if args.candidate else "original"
    payload = {"experiment": "multiseed", "candidate": bool(args.candidate),
               "seeds": list(args.seeds), "runs": records, "summary": summary}
    path = _record(f"multiseed_{tag}_{args.seeds[0]}_{args.seeds[-1]}",
                   payload, subdir="multiseed")
    print(json.dumps(summary, indent=2, default=str))
    print(f"saved: {path}")
def cmd_crossval(args) -> None:
    from isdsx.engine import load_encoded, git_head, timestamp
    from isdsx.evaluation.metrics import binary_classification_metrics, rule_statistics
    _activate_package(args.candidate)
    config = load_config(args.config)
    p = _load_params(config)
    from sklearn.model_selection import StratifiedKFold

    db, labels, _ = load_encoded(p["data_path"])
    label_set = sorted(set(labels))
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=p["seed"])
    fold_results = []
    for fold, (tr_idx, te_idx) in enumerate(skf.split(db, labels)):
        X_tr = [db[i] for i in tr_idx]
        y_tr = [labels[i] for i in tr_idx]
        X_te = [db[i] for i in te_idx]
        y_te = [labels[i] for i in te_idx]
        from ISDS import train as train_mod
        if args.candidate:
            rules = train_mod.fit(X_tr, y_tr, k=p["k"], max_rule=p["max_rule"],
                                  particles=p["particles"], max_iter=p["max_iter"],
                                  c1=p["c1"], c2=p["c2"], c3=p["c3"], c4=p["c4"],
                                  seed=p["seed"] + fold, workers=args.workers)
        else:
            rules = train_mod.fit(X_tr, y_tr, k=p["k"], max_rule=p["max_rule"])
        from ISDS import utils as utils_mod
        preds = [utils_mod.predict_seq(seq, rules, label_set)[0] for seq in X_te]
        m = binary_classification_metrics(y_te, preds)
        m.update(rule_statistics(rules))
        m["fold"] = fold
        fold_results.append(m)

    fields = ["accuracy", "f1_macro", "mcc", "rule_count"]
    summary = {f: summarize(fold_results, f) for f in fields}
    tag = "candidate" if args.candidate else "original"
    payload = {"experiment": "crossval", "candidate": bool(args.candidate),
               "folds": args.folds, "seed": p["seed"],
               "fold_results": fold_results, "summary": summary,
               "git_head": git_head(), "timestamp": timestamp()}
    path = _record(f"crossval_{tag}_{args.folds}f", payload, subdir="crossval")
    print(json.dumps(summary, indent=2, default=str))
    print(f"saved: {path}")


def cmd_robustness(args) -> None:
    from isdsx.engine import run_pipeline
    _activate_package(args.candidate)
    config = load_config(args.config)
    p = _load_params(config)

    noise_levels = args.noise or [0.0, 0.05, 0.10, 0.20]
    rows = []
    for noise in noise_levels:
        result = run_pipeline(
            data_path=p["data_path"], legacy=not args.candidate,
            seed=p["seed"], test_size=p["test_size"],
            k=p["k"], max_rule=p["max_rule"],
            particles=p["particles"], max_iter=p["max_iter"],
            c1=p["c1"], c2=p["c2"], c3=p["c3"], c4=p["c4"],
            workers=args.workers, noise=noise, quiet=True)
        row = {"noise": noise}
        row.update(result["metrics"])
        rows.append(row)

    tag = "candidate" if args.candidate else "original"
def cmd_convergence(args) -> None:
    """Record SBPSO convergence curves for a single label's optimization."""
    from isdsx.engine import load_encoded, git_head, timestamp
    from isdsx.evaluation.metrics import rule_statistics
    _activate_package(args.candidate)
    config = load_config(args.config)
    p = _load_params(config)

    db, labels, _ = load_encoded(p["data_path"])
    label_set = sorted(set(labels))
    # Optimize one representative label's rules and record per-iteration curves.
    from ISDS.utils import split_by_label
    from ISDS.dpminer import DPMinier
    from ISDS.rule import fitness_function
    from ISDS.sbpso import SBPSO

    curves = {}
    for label in label_set[:2]:
        obj, other = split_by_label(db, labels, label)
        miner = DPMinier(obj, other, label)
        rules = miner.run(p["k"], p["max_rule"])
        max_rl = max(len(r.pattern) for r in rules)
        sso = SBPSO(len(rules), rules, fitness_function, max_iter=p["max_iter"],
                    c_1=p["c1"], c_2=p["c2"], c_3=p["c3"], c_4=p["c4"],
                    seed=p["seed"], adaptive=getattr(args, "adaptive", False))
        sso.run()
        curves[label] = {
            "gbest_value_hist": [float(v) for v in sso.gbest_value_hist],
            "iterations": len(sso.gbest_value_hist),
            "final_value": float(sso.g_best_value),
            "rule_stats": rule_statistics([rules[i] for i in sso.g_best]),
        }
    tag = "candidate" if args.candidate else "original"
    payload = {"experiment": "convergence", "candidate": bool(args.candidate),
               "seed": p["seed"], "max_iter": p["max_iter"],
               "label_curves": curves, "git_head": git_head(),
               "timestamp": timestamp()}
    path = _record(f"convergence_{tag}", payload, subdir="convergence")
    for label, c in curves.items():
        print(f"label={label} final={c['final_value']:.4f} "
              f"iters={c['iterations']}")
    print(f"saved: {path}")


def cmd_durability(args) -> None:
    """Repeated execution: crashes, exceptions, drift (Phase 15)."""
    from isdsx.engine import run_pipeline
    _activate_package(args.candidate)
    config = load_config(args.config)
    p = _load_params(config)

    rows = []
    failures = 0
    for i in range(args.repeats):
        try:
            result = run_pipeline(
                data_path=p["data_path"], legacy=not args.candidate,
                seed=p["seed"] + i, test_size=p["test_size"],
                k=p["k"], max_rule=p["max_rule"],
                particles=p["particles"], max_iter=p["max_iter"],
                c1=p["c1"], c2=p["c2"], c3=p["c3"], c4=p["c4"],
                workers=args.workers, quiet=True)
            rows.append({"run": i, **result["metrics"]})
        except Exception as exc:  # noqa: BLE001
            failures += 1
            rows.append({"run": i, "error": str(exc)})
    tag = "candidate" if args.candidate else "original"
    payload = {"experiment": "durability", "candidate": bool(args.candidate),
               "repeats": args.repeats, "failures": failures,
               "rows": rows}
    path = _record(f"durability_{tag}", payload, subdir="durability")
    ok_runs = [r for r in rows if "error" not in r]
    if ok_runs:
        print(f"completed={len(ok_runs)}/{args.repeats} "
              f"acc_mean={sum(r['accuracy'] for r in ok_runs)/len(ok_runs):.4f}")
    if failures:
        print(f"FAILURES: {failures}")
    print(f"saved: {path}")


def _add_common(parser, add_config=True):
    if add_config:
        parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--candidate", action="store_true",
                        help="use ISDS_X/ISDS candidate package")
    parser.add_argument("--workers", type=int, default=1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m isdsx",
                                     description="ISDS-X experiment CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    pe = sub.add_parser("eval")
    _add_common(pe)
    pe.add_argument("--noise", type=float, default=0.0)

    pm = sub.add_parser("multiseed")
    _add_common(pm)
    pm.add_argument("--seeds", nargs="+", type=int,
                    default=[42, 43, 44, 45, 46])

    pc = sub.add_parser("crossval")
    _add_common(pc)
    pc.add_argument("--folds", type=int, default=5)

    pr = sub.add_parser("robustness")
    _add_common(pr)
    pr.add_argument("--noise", nargs="+", type=float,
                    default=[0.0, 0.05, 0.10, 0.20])

    pconv = sub.add_parser("convergence")
    _add_common(pconv)
    pconv.add_argument("--adaptive", action="store_true")

    pd = sub.add_parser("durability")
    _add_common(pd)
    pd.add_argument("--repeats", type=int, default=5)

    pa = sub.add_parser("ablation")
    _add_common(pa, add_config=False)
    pcmp = sub.add_parser("compare")
    _add_common(pcmp, add_config=False)
    pf = sub.add_parser("features")
    _add_common(pf, add_config=False)
    pf.add_argument("--top-k", type=int, default=None)
    pf.add_argument("--min-mi", type=float, default=0.0)
    pp = sub.add_parser("profile")
    _add_common(pp)
    pp.add_argument("--max-iter", type=int, default=5)
    pp.add_argument("--output", default="results/profile.prof")
    ps = sub.add_parser("scale")
    _add_common(ps)
    ps.add_argument("--fractions", nargs="+", type=float,
                    default=[0.25, 0.5, 0.75, 1.0])

    ph = sub.add_parser("hpo")
    _add_common(ph)
    ph.add_argument("--n-trials", type=int, default=8)

    pmem = sub.add_parser("memory")
    _add_common(pmem)
    pmem.add_argument("--max-iter", type=int, default=20)

    pst = sub.add_parser("stats")
    _add_common(pst, add_config=False)
    pst.add_argument("--metric", default="accuracy")

    pex = sub.add_parser("experiment")
    pex.add_argument("--config", default=str(DEFAULT_CONFIG))
    pstage1 = sub.add_parser("stage1")
    pstage1.add_argument("--config", default=str(ROOT / "configs" / "final.yaml"))
    pstage1.add_argument("--seed", type=int, default=None)
    pstage2 = sub.add_parser("stage2")
    pstage2.add_argument("--config", default=str(ROOT / "configs" / "final.yaml"))
    pstage2.add_argument("--seeds", nargs="+", type=int,
                         default=[42, 43, 44, 45, 46])
    pstage2.add_argument("--folds", type=int, default=5)
    paudit = sub.add_parser("audit")
    paudit.add_argument("--config", default=str(DEFAULT_CONFIG))

    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "eval":
        cmd_eval(args)
    elif args.command == "multiseed":
        cmd_multiseed(args)
    elif args.command == "crossval":
        cmd_crossval(args)
    elif args.command == "robustness":
        cmd_robustness(args)
    elif args.command == "convergence":
        cmd_convergence(args)
    elif args.command == "durability":
        cmd_durability(args)
    elif args.command == "ablation":
        from isdsx.ablation import run_ablation_cli
        run_ablation_cli(args)
    elif args.command == "compare":
        from isdsx.compare import run_compare_cli
        run_compare_cli(args)
    elif args.command == "features":
        from isdsx.featureselection_cli import run_features_cli
        run_features_cli(args)
    elif args.command == "profile":
        from isdsx.profiling import run_profile_cli
        run_profile_cli(args)
    elif args.command == "scale":
        from isdsx.scalability import run_scale_cli
        run_scale_cli(args)
    elif args.command == "hpo":
        from isdsx.hpo import run_hpo_cli
        run_hpo_cli(args)
    elif args.command == "memory":
        from isdsx.memory import run_memory_cli
        run_memory_cli(args)
    elif args.command == "stats":
        from isdsx.statistics_cli import run_stats_cli
        run_stats_cli(args)
    elif args.command == "experiment":
        from isdsx.experiment import run_final_cli
        raise SystemExit(run_final_cli(args))
    elif args.command == "stage1":
        from isdsx.experiments.stage1 import run_stage1_cli
        raise SystemExit(run_stage1_cli(args))
    elif args.command == "stage2":
        from isdsx.experiments.stage2 import run_stage2_cli
        raise SystemExit(run_stage2_cli(args))
    elif args.command == "audit":
        from isdsx.audit import run_audit_cli
        run_audit_cli(args)


if __name__ == "__main__":
    main()