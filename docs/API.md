# API & Dashboard (Phases 27–28)

## Start

```bash
python -m isdsx.api --port 8000
```

By default the API trains the model on startup (baseline config). Use
`--no-train` to start untrained and call `POST /train` later.

## Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | server status + trained flag |
| POST | `/train` | (re)train using the baseline config |
| GET | `/metrics` | last evaluation metrics |
| GET | `/rules` | mined rules (label, pattern, precision, covers) |
| GET | `/predict?seq=t1 t2 ...` | classify a token sequence + explanation |
| GET | `/experiments` | list saved experiment JSON files |
| GET | `/static` | interactive dashboard |

## Example

```bash
curl http://127.0.0.1:8000/health
curl "http://127.0.0.1:8000/predict?seq=5%2019%2044"
curl -X POST http://127.0.0.1:8000/train
```

## Dashboard

Open `http://127.0.0.1:8000/static` in a browser: view health, metrics, rules,
predict a sequence with explanation, and browse saved experiments.

## Upgrade path

The stdlib server is intentional (zero dependencies). If FastAPI is added later,
the handlers map 1:1 to FastAPI routes:
`/train`, `/predict`, `/metrics`, `/rules`, `/health`, `/experiments`.