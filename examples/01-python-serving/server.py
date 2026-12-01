#!/usr/bin/env python3
"""Serve a boxwood model over HTTP with the Python standard library.

``POST /predict`` takes a JSON object ``{"rows": [{"x0": 0.1, ..., "color": "red", "city": "city_03"}, ...]}``
and answers ``{"prediction": [[...], ...]}``, one list of ``n_outputs`` values per row (a probability
for the classifiers, the value for regression). A missing numeric value is ``null``.

The model is loaded once at start; every request is one ``predict`` call on a pandas frame of the
request's rows. A real deployment would put this behind a production server, but the boxwood part
stays the same: one ensemble, shared read-only by the request threads.

    python examples/01-python-serving/server.py --task binary --port 8000
    curl -s localhost:8000/predict -d '{"rows": [{"x0": 0.5, "x1": -1, "x2": 0, "x3": 1, "x4": 2,
                                                  "x5": null, "color": "red", "city": "city_03"}]}'

``--self-test`` starts the server on a free port, sends it the test observations and checks the
answers against a direct ``predict``; the end-to-end tests run it that way.
"""

import argparse
import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

import boxwood as bw

MODELS = Path(__file__).resolve().parents[1] / "models"
COLUMNS = ["x0", "x1", "x2", "x3", "x4", "x5", "color", "city"]


def make_handler(ens: bw.ObliviousTreeEnsemble) -> type:
    """A request handler class that predicts with `ens`."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 (the name http.server calls)
            if self.path != "/predict":
                self.send_error(404)
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                # None (JSON null) becomes NaN, boxwood's missing value.
                frame = pd.DataFrame(body["rows"], columns=COLUMNS).fillna({c: np.nan for c in COLUMNS[:6]})
                prediction = ens.predict(frame).tolist()
            except (ValueError, KeyError, TypeError) as error:  # bw.Error is a ValueError
                self.send_error(400, str(error))
                return
            answer = json.dumps({"prediction": prediction}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(answer)))
            self.end_headers()
            self.wfile.write(answer)

        def log_message(self, *args) -> None:  # quiet
            pass

    return Handler


def self_test(ens: bw.ObliviousTreeEnsemble, task: str) -> None:
    """Serve on a free port, post the test observations and compare with a direct predict."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(ens))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        test = pd.read_csv(MODELS / task / "test.csv", dtype={"color": str, "city": str},
                           float_precision="round_trip")[COLUMNS]
        rows = test.replace({np.nan: None}).to_dict(orient="records")
        url = f"http://127.0.0.1:{server.server_address[1]}/predict"
        # Python's json writes inf as Infinity and reads it back: not standard JSON, but what Python clients send.
        request = urllib.request.Request(url, data=json.dumps({"rows": rows}).encode(), method="POST")
        with urllib.request.urlopen(request) as response:
            served = np.asarray(json.loads(response.read())["prediction"])
        # JSON carries a float64 exactly (repr is the shortest exact form), so the bits survive.
        assert np.array_equal(served, ens.predict(test)), "served predictions differ"
        print(f"{task}: served {len(rows)} predictions over HTTP, equal to predict()")
    finally:
        server.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=("regression", "binary", "multiclass"), default="binary")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--self-test", action="store_true", help="check every task once and exit")
    args = parser.parse_args()

    def load(task: str) -> bw.ObliviousTreeEnsemble:
        return bw.ObliviousTreeEnsemble.from_catboost_json((MODELS / task / "model.json").read_text(encoding="utf-8"))

    if args.self_test:
        for task in ("regression", "binary", "multiclass"):
            self_test(load(task), task)
        return
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(load(args.task)))
    print(f"serving the {args.task} model on http://127.0.0.1:{args.port}/predict")
    server.serve_forever()


if __name__ == "__main__":
    main()
