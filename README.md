## ISDS and ISDS-X

This repository contains the original Interpretable Sequence Classification via Decision Set (ISDS) implementation, a separate ISDS-X candidate, and experiment/evaluation tooling. The original implementation is retained under `ISDS/`; the candidate core remains under `ISDS_X/ISDS/`; `isdsx/` provides the shared CLI, experiment workflows, metrics, showcase models, and weighted-LCS utilities. The audit and migration plan documents the current boundaries and known import ambiguity.

## Requirements and Setup

The pinned dependency set was verified with Python 3.13.15 on Windows. From the repository root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run

```powershell
# Original ISDS baseline
python experiments/run_baseline.py --config configs/baseline.yaml

# ISDS/ISDS-X evaluation (the candidate requires --candidate)
python -m isdsx eval --config configs/baseline.yaml
python -m isdsx eval --config configs/baseline.yaml --candidate

# Final hybrid showcase holdout
python -m isdsx experiment --config configs/final.yaml

# Tests
python -m pytest -q
```

The final showcase writes a unique directory under `results/final/runs/`, preserving earlier result files. Experiment outputs under `results/` are ignored by Git; retain the run directory and its metadata when archiving results.

## Results and Documentation

Historical results are kept as separate snapshots. The 96.54% showcase and the earlier 96.1538% record are not interchangeable. The corrected 2026-12-08 rerun and its prediction-level verification are documented in [docs/PROJECT_AUDIT_AND_MIGRATION_PLAN.md](docs/PROJECT_AUDIT_AND_MIGRATION_PLAN.md); historical measurements remain labelled in [docs/RESULTS.md](docs/RESULTS.md).

See [docs/README.md](docs/README.md) for the broader CLI guide, [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the current pipeline, and [docs/API.md](docs/API.md) for API usage.

---

#### Cite
If you find this work useful, please consider citing:

```bibtex
@ARTICLE{ISDS,
  author={Li, Pengju and Dong, Junjie and Jiang, Mudi and Liu, Xinying and Hu, Lianyu and He, Zengyou},
  journal={IEEE Transactions on Knowledge and Data Engineering},
  title={Interpretable Sequence Classification via Decision Set},
  year={2026},
  volume={38},
  number={5},
  pages={2927-2939},
  doi={10.1109/TKDE.2026.3665720}
}
```






