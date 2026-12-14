"""JSONL trace of every model turn and tool call, plus a terminal viewer."""

from __future__ import annotations

import json
import time
from pathlib import Path

# USD per million tokens, claude-opus-5-5 (input, output, cache write, cache read)
PRICE = {"input": 4.0, "output": 20.0, "cache_write": 5.0, "cache_read": 0.20}


class Tracer:
    def __init__(self, path: Path):
        self.path = path
        self.t0 = time.time()
        self.tokens = {"input": 0, "output": 0, "cache_write": 0, "cache_read": 0}

    def log(self, kind: str, **fields):
        rec = {"t": round(time.time() - self.t0, 2), "kind": kind, **fields}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    def add_usage(self, u):
        self.tokens["input"] += u.input_tokens or 0
        self.tokens["output"] += u.output_tokens or 0
        self.tokens["cache_write"] += getattr(u, "cache_creation_input_tokens", 0) or 0
        self.tokens["cache_read"] += getattr(u, "cache_read_input_tokens", 0) or 0

    def cost(self) -> float:
        return round(sum(self.tokens[k] * PRICE[k] / 1e6 for k in PRICE), 4)


def _short(x, n=160):
    s = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 1] + "…"


def show(run_dir: Path):
    for line in (run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        t, k = f"{r['t']:7.1f}s", r["kind"]
        if k == "task":
            print(f"{t}  TASK      {_short(r['task'], 200)}")
        elif k == "model":
            for th in r.get("thinking", []):
                print(f"{t}  thinks    {_short(th)}")
            for tx in r.get("text", []):
                print(f"{t}  says      {_short(tx)}")
            print(f"{t}  turn {r['turn']:<3}  stop={r['stop_reason']}  in={r['usage']['input']} "
                  f"out={r['usage']['output']}")
        elif k == "tool":
            flag = "ERROR " if r.get("error") else ""
            print(f"{t}  → {r['name']:<16}{_short(r['input'], 110)}")
            print(f"{t}    {flag}{r['ms']} ms  {_short(r['output'], 140)}")
        elif k == "verify":
            v = r["result"]
            print(f"{t}  VERIFY    claims ok={v['claims_ok']} failed={v['claims_failed']}")
            for c in v["checks"]:
                if c["status"] != "ok":
                    print(f"{t}    ✗ {_short(c['statement'], 90)} — {c['why']}")
            for w in v["warnings"]:
                print(f"{t}    ! {w}")
        elif k == "end":
            print(f"{t}  END       {r['reason']}  turns={r['turns']}  cost=${r['cost_usd']}  "
                  f"tokens={r['tokens']}")
