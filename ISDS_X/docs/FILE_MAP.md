# File-by-file upgrade map

| File | Upgrade | Risk | Status |
|---|---|---|---|
| `ISDS/dpminer.py` | deterministic ordering + support cache | Medium | Candidate |
| `ISDS/sbpso.py` | local RNG + deterministic universe + fitness cache + early stop | High | Candidate |
| `ISDS/utils.py` | linear-memory LCS + robust parsing + deterministic prediction | Medium | Candidate |
| `ISDS/rule.py` | safe MCC + rule metrics + cached fitness | Low/Medium | Candidate |
| `ISDS/train.py` | deterministic aggregation + configurable workers/seeds | High | Candidate |
| `experiments/run_profile.py` | cProfile measurement | Low | Ready |
| `experiments/run_ablation.py` | controlled experiment plan | Low | Ready |
| `experiments/run_multiseed.py` | multi-seed plan scaffold | Low | Scaffold |
| `experiments/run_robustness.py` | robustness plan scaffold | Low | Scaffold |
| `tests/*` | core regression checks | Low | Ready |
