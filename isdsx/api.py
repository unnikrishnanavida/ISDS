"""ISDS-X API layer (Phase 27).

A zero-dependency HTTP server (stdlib ``http.server``) exposing the trained
model and experiment results. FastAPI is the documented upgrade path.

Endpoints:
    GET  /health
    GET  /metrics
    GET  /rules
    GET  /predict?seq=token1 token2 ...
    POST /train
    GET  /experiments
    GET  /static            (interactive dashboard, Phase 28)
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

_STATE: Dict[str, Any] = {"rules": None, "labels_set": None, "trained": False}


class _Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, payload: Any) -> None:
        body = json.dumps(payload, indent=2, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802 (http.server API)
        path = self.path.split("?")[0]
        query = self.path.split("?", 1)[1] if "?" in self.path else ""
        params = {}
        if query:
            for pair in query.split("&"):
                if "=" in pair:
                    k, v = pair.split("=", 1)
                    params[k] = v
        if path == "/health":
            self._send(200, {"status": "ok", "trained": _STATE["trained"]})
        elif path == "/metrics":
            self._send(200, _STATE.get("metrics", {"trained": False}))
        elif path == "/rules":
            self._send(200, _dump_rules())
        elif path == "/experiments":
            files = []
            if RESULTS_DIR.exists():
                for f in sorted(RESULTS_DIR.glob("**/*.json")):
                    files.append(str(f.relative_to(RESULTS_DIR)))
            self._send(200, {"experiment_files": files})
        elif path == "/predict":
            if not _STATE["trained"]:
                self._send(400, {"error": "model not trained"})
                return
            tokens = params.get("seq", "").split()
            index = _STATE.get("itemset_index", {})
            encoded = [index.get(t, -1) for t in tokens]
            from ISDS import utils
            pred, mtype = utils.predict_seq(encoded, _STATE["rules"],
                                            _STATE["labels_set"])
            from isdsx.explain import explain_prediction
            expl = explain_prediction(encoded, _STATE["rules"], _STATE["labels_set"])
            self._send(200, {"prediction": pred, "match_type": mtype,
                             "explanation": expl})
        elif path == "/static":
            body = STATIC_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        if self.path.startswith("/train"):
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length) if length else b"{}"
            payload = json.loads(raw or b"{}")
            result = train(payload)
            self._send(200 if result.get("ok") else 500, result)
        else:
            self._send(404, {"error": "not found"})

    def log_message(self, *args):
        pass


def _dump_rules() -> Dict[str, Any]:
    if not _STATE["trained"]:
        return {"error": "model not trained"}
    rules = []
    for idx, r in enumerate(_STATE["rules"]):
        rules.append({
            "index": idx, "label": str(r.label), "pattern": list(r.pattern),
            "precision": float(getattr(r, "precision", 0.0)),
            "pos_covers": len(getattr(r, "pos_cover_set", set())),
            "neg_covers": len(getattr(r, "neg_cover_set", set())),
        })
    return {"rule_count": len(rules), "rules": rules}


def train(payload=None):
    """Train the model in-process using the baseline config."""
    from isdsx.core.configuration import load_config
    from isdsx.engine import load_encoded, run_pipeline
    config = load_config(ROOT / "configs" / "baseline.yaml")
    seed = int(config["experiment"]["seed"])
    data_path = ROOT / config["data"]["filepath"]
    res = run_pipeline(
        data_path=data_path, legacy=True, seed=seed,
        test_size=float(config["data"]["test_size"]),
        k=int(config["mining"]["k"]), max_rule=int(config["mining"]["max_rule"]),
        particles=int(config["optimization"]["particles"]),
        max_iter=int(config["optimization"]["max_iter"]),
        c1=1.0, c2=1.0, c3=1.0, c4=1.0, workers=1, quiet=True)
    _STATE["rules"] = res["rules"]
    _STATE["labels_set"] = res["labels_set"]
    _, _, itemset = load_encoded(data_path)
    _STATE["itemset_index"] = {c: i + 1 for i, c in enumerate(itemset)}
    _STATE["trained"] = True
    _STATE["metrics"] = res["metrics"]
    return {"ok": True, "metrics": res["metrics"]}


def serve(host="127.0.0.1", port=8000, auto_train=True):
    if auto_train:
        train()
    server = ThreadingHTTPServer((host, port), _Handler)
    print(f"ISDS-X API on http://{host}:{port}  (trained={_STATE['trained']})")
    print(f"Dashboard: http://{host}:{port}/static")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down")
    finally:
        server.server_close()


STATIC_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>ISDS-X Dashboard</title>
<style>
body{font-family:system-ui,sans-serif;margin:2rem;color:#222}
h1{color:#1a4f8b}code{background:#f0f0f0;padding:2px 5px;border-radius:4px}
.card{border:1px solid #ddd;border-radius:8px;padding:1rem;margin:1rem 0;max-width:820px}
button{background:#1a4f8b;color:#fff;border:0;padding:.5rem 1rem;border-radius:6px;cursor:pointer}
pre{background:#f8f8f8;padding:1rem;overflow:auto;border-radius:6px;max-height:420px}
</style>
</head>
<body>
<h1>ISDS-X Research Dashboard</h1>
<div class="card"><button onclick="train()">Retrain Model</button><span id="train-msg"></span></div>
<div class="card"><h3>Health</h3><pre id="health">loading...</pre></div>
<div class="card"><h3>Metrics</h3><pre id="metrics">loading...</pre></div>
<div class="card"><h3>Rules</h3><pre id="rules">loading...</pre></div>
<div class="card"><h3>Predict a Sequence</h3>
<input id="seq" size="60" placeholder="space-separated tokens, e.g. 5 19 44">
<button onclick="predict()">Predict</button><pre id="pred">--</pre></div>
<div class="card"><h3>Saved Experiments</h3><pre id="experiments">loading...</pre></div>
<script>
async function get(url){const r=await fetch(url);return r.json();}
async function show(){
  document.getElementById('health').textContent = JSON.stringify(await get('/health'),null,2);
  document.getElementById('metrics').textContent = JSON.stringify(await get('/metrics'),null,2);
  document.getElementById('rules').textContent = JSON.stringify(await get('/rules'),null,2);
  document.getElementById('experiments').textContent = JSON.stringify(await get('/experiments'),null,2);
}
async function train(){
  document.getElementById('train-msg').textContent='training...';
  const r = await fetch('/train',{method:'POST',body:'{}'});
  document.getElementById('train-msg').textContent='done';
  show();
}
async function predict(){
  const seq = document.getElementById('seq').value;
  const r = await fetch('/predict?seq='+encodeURIComponent(seq));
  document.getElementById('pred').textContent = JSON.stringify(await r.json(),null,2);
}
show();
</script>
</body>
</html>"""


def main():
    import argparse
    parser = argparse.ArgumentParser(description="ISDS-X API server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-train", action="store_true")
    args = parser.parse_args()
    serve(args.host, args.port, auto_train=not args.no_train)


if __name__ == "__main__":
    main()