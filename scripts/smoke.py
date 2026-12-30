"""End-to-end smoke test of the real server process over HTTP — the same path the SwiftUI app uses.

    python scripts/smoke.py /path/to/folder "sunset over water"            # real model on the GPU
    python scripts/smoke.py /path/to/folder "red" --embedder fake          # no model needed
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def call(base: str, token: str, method: str, path: str, body: dict | None = None):
    req = urllib.request.Request(base + path, method=method, data=json.dumps(body).encode() if body else None,
                                 headers={"x-token": token, "content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("query")
    ap.add_argument("--embedder", default="mobileclip")
    ap.add_argument("--cache-dir", default=None)
    args = ap.parse_args()

    cmd = [sys.executable, "-m", "imgsearch", "serve", "--embedder", args.embedder]
    if args.cache_dir:
        cmd += ["--cache-dir", args.cache_dir]
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, text=True)
    try:
        line = proc.stdout.readline()
        assert line.startswith("IMGSEARCH_LISTENING"), f"unexpected first line: {line!r}"
        info = json.loads(line.split(" ", 1)[1])
        base, token = f"http://{info['host']}:{info['port']}", info["token"]
        print("server on", base)

        for _ in range(100):                                   # wait for /health
            try:
                urllib.request.urlopen(base + "/health", timeout=1)
                break
            except Exception:
                time.sleep(0.2)

        print("auth check (no token):", _status_without_token(base), "(expect 401)")

        while True:                                            # wait for the model to load
            _, st = call(base, token, "GET", "/status")
            state = st["embedder"]["state"]
            if state != "loading":
                break
            time.sleep(0.5)
        if state == "error":
            print("MODEL/GPU ERROR:", st["embedder"]["error"])
            return 2
        d = st["embedder"]["diagnostics"]
        print(f"model {d['model']} on {d['device']} ({d.get('chip')}), self-test: {d['self_test']}")

        code, body = call(base, token, "POST", "/index", {"path": args.folder})
        print("index ->", code, body)
        if code != 202:
            return 1
        while True:
            _, st = call(base, token, "GET", "/status")
            p = st["indexing"]
            print(f"\r[{p['phase']}] {p['done']}/{p['total']}  {p['images_per_sec']} img/s  "
                  f"GPU busy {p['gpu_busy_pct']}%  errors {p['errors']}   ", end="", flush=True)
            if not st["indexing_active"] and p["phase"] in ("done", "error", "cancelled"):
                break
            time.sleep(1)
        print("\n", p["message"])

        code, res = call(base, token, "POST", "/search", {"query": args.query, "k": 5})
        print(f"search '{args.query}' -> {code}, {len(res.get('hits', []))} hits in {res.get('took_ms')} ms")
        for h in res.get("hits", []):
            print(f"  {h['score']:.3f}  {h['rel_path']}")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            proc.kill()


def _status_without_token(base: str) -> int:
    try:
        urllib.request.urlopen(base + "/status", timeout=5)
        return 200
    except urllib.error.HTTPError as e:
        return e.code


if __name__ == "__main__":
    sys.exit(main())
