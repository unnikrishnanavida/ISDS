"""Print a compact summary of all experiment result JSONs."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def main():
    results_dir = ROOT / "results"
    for sub in sorted([d for d in results_dir.iterdir() if d.is_dir()]):
        for f in sorted(sub.glob("*.json")):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            # Identify metric rows flexibly.
            rows = None
            if "rows" in data and isinstance(data["rows"], list):
                rows = data["rows"]
            elif "fold_results" in data and isinstance(data["fold_results"], list):
                rows = data["fold_results"]
            elif "runs" in data and isinstance(data["runs"], list):
                rows = data["runs"]
            if rows is None:
                continue
            print(f"\n## {sub}/{f.name}")
            for r in rows:
                if "error" in r:
                    print(f"   {r.get('run','?'):>3}: ERROR {r['error']}")
                    continue
                keys = [k for k in ("noise", "run", "fold", "seed") if k in r]
                label = " ".join(f"{k}={r[k]}" for k in keys)
                acc = r.get("accuracy")
                f1 = r.get("f1_macro")
                mcc = r.get("mcc")
                rules = r.get("rule_count")
                rt = r.get("runtime_total") or r.get("runtime")
                print(f"   {label:<22} acc={_fmt(acc):>7} f1={_fmt(f1):>7} "
                      f"mcc={_fmt(mcc):>7} rules={rules} rt={_fmt(rt):>7}")


if __name__ == "__main__":
    main()