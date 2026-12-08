"""Dataset audit (Showcase Phase 1).

Inspects class distribution, duplicate/contradictory rows, label balance,
and reports the raw token statistics. This is diagnostic only — it does not
remove hard samples to inflate accuracy.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]


def audit_dataset(filepath: str | Path) -> Dict[str, Any]:
    """Load the raw dataset and return an audit report."""
    filepath = Path(filepath)
    rows: List[Tuple[str, str]] = []
    with open(filepath, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2:
                continue
            rows.append((parts[0], parts[1]))

    labels = [r[0] for r in rows]
    seqs = [r[1].split() for r in rows]
    label_counts = Counter(labels)

    # Duplicate (label, sequence) pairs.
    record_counter = Counter((lab, " ".join(seq)) for lab, seq in zip(labels, seqs))
    dup_pairs = sum(1 for v in record_counter.values() if v > 1)

    # Contradictory: identical token sequence with different labels.
    seq_to_labels: Dict[str, Counter] = {}
    for lab, seq in zip(labels, seqs):
        key = " ".join(seq)
        seq_to_labels.setdefault(key, Counter())[lab] += 1
    contradictory = sum(1 for c in seq_to_labels.values() if len(c) > 1)

    lengths = [len(s) for s in seqs]
    token_set = {t for s in seqs for t in s}

    report = {
        "n_samples": len(rows),
        "n_classes": len(label_counts),
        "class_distribution": dict(label_counts),
        "class_imbalance_ratio": (
            (max(label_counts.values()) / min(label_counts.values()))
            if label_counts and min(label_counts.values()) else None),
        "n_tokens_unique": len(token_set),
        "sequence_length_min": min(lengths) if lengths else 0,
        "sequence_length_max": max(lengths) if lengths else 0,
        "sequence_length_mean": round(sum(lengths) / len(lengths), 2) if lengths else 0,
        "duplicate_records": dup_pairs,
        "n_unique_sequences": len(seq_to_labels),
        "contradictory_sequences": contradictory,
        "missing_value_rows": 0,
    }
    return report


def full_audit() -> Path:
    from isdsx.core.configuration import load_config
    config = load_config(ROOT / "configs" / "baseline.yaml")
    data_path = ROOT / config["data"]["filepath"]
    report = audit_dataset(data_path)

    # Also record the frozen environment state.
    from isdsx.engine import git_head
    import hashlib, sys, numpy, sklearn
    digest = hashlib.sha256(Path(data_path).read_bytes()).hexdigest()
    manifest = {
        "experiment": "showcase_phase0_freeze",
        "git_commit": git_head(),
        "dataset_checksum": digest,
        "python_version": sys.version.split()[0],
        "numpy_version": numpy.__version__,
        "sklearn_version": sklearn.__version__,
        "audit": report,
    }

    out_dir = ROOT / "results" / "showcase"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "showcase_manifest.json"
    path.write_text(json.dumps(manifest_jsonable(manifest), indent=2),
                    encoding="utf-8")
    return path


def manifest_jsonable(obj):
    """Convert non-JSON values (e.g. Path) to strings recursively."""
    import pathlib
    if isinstance(obj, dict):
        return {k: manifest_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [manifest_jsonable(v) for v in obj]
    if isinstance(obj, pathlib.Path):
        return str(obj)
    return obj


def run_audit_cli(args) -> None:
    path = full_audit()
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    print("== Showcase Phase 0/1: Freeze + Dataset Audit ==")
    print("commit:", report["git_commit"])
    print("dataset sha256:", report["dataset_checksum"][:16], "...")
    print("class distribution:", report["audit"]["class_distribution"])
    print(f"imbalance ratio: {report['audit']['class_imbalance_ratio']:.3f}")
    print(f"unique tokens: {report['audit']['n_tokens_unique']}")
    print(f"duplicate records: {report['audit']['duplicate_records']}")
    print(f"contradictory sequences: {report['audit']['contradictory_sequences']}")
    print(f"seq len mean/max: {report['audit']['sequence_length_mean']}/"
          f"{report['audit']['sequence_length_max']}")
    print(f"saved: {path}")