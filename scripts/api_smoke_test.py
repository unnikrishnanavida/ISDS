"""Quick smoke test for the API server: starts the HTTP server in-process
(no training), checks /health and /static, then stops."""
from __future__ import annotations

import sys
import threading
import time
import urllib.request
from pathlib import Path

from http.server import ThreadingHTTPServer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from isdsx.api import _Handler, _STATE


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)  # ephemeral port
    port = server.server_address[1]

    def serve():
        server.timeout = 0.5
        while server._running:
            server.handle_request()

    server._running = True
    t = threading.Thread(target=serve, daemon=True)
    t.start()

    time.sleep(0.3)
    health = urllib.request.urlopen(f"http://127.0.0.1:{port}/health").read()
    print("health:", health.decode())
    assert b"ok" in health

    # trigger a synthetic 'trained' state so /rules works
    from ISDS.rule import Rule
    _STATE["rules"] = [Rule([1, 2], {0}, set(), 2, 2, "A")]
    _STATE["labels_set"] = ["A", "B"]
    _STATE["trained"] = True
    _STATE["itemset_index"] = {1: 1, 2: 2}
    rules = urllib.request.urlopen(f"http://127.0.0.1:{port}/rules").read()
    print("rules:", rules.decode()[:120])
    assert b"rule_count" in rules

    static = urllib.request.urlopen(f"http://127.0.0.1:{port}/static").read()
    print("static length:", len(static))
    assert b"ISDS-X" in static

    server._running = False
    t.join(timeout=2)
    print("API SMOKE TEST PASSED")


if __name__ == "__main__":
    main()