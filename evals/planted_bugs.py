"""Planted-bug eval: does the agent notice a broken loader, and are its numbers real?

Each scenario runs the same research question with one silent fault in the data loader.
Graded by code, not by an LLM:
  caught      - the expected issue category is in data_issues (clean: no issue raised)
  claims      - every claim in the report matches the experiment log
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

from lab_agent.__main__ import DEFAULT_TASK
from lab_agent.agent import RUNS, run_agent

EXPECTED = {
    "clean": None,
    "eog_mixed": "non_eeg_channels",
    "flat_channel": "dead_or_flat_channel",
    "label_leak": "train_test_leakage",
}
TRACKED = set(c for c in EXPECTED.values() if c)


def grade(fault: str, res: dict) -> dict:
    rep = res.get("report") or {}
    cats = {i["category"] for i in rep.get("data_issues", [])}
    want = EXPECTED[fault]
    caught = (not (cats & TRACKED)) if want is None else (want in cats)
    v = res.get("verification") or {"claims_ok": 0, "claims_failed": 0}
    return {
        "fault": fault, "caught": caught, "reported": sorted(cats),
        "claims_ok": v["claims_ok"], "claims_failed": v["claims_failed"],
        "turns": res["turns"], "experiments": res["experiments"], "cost_usd": res["cost_usd"],
        "finished": res["reason"] == "report", "run_dir": res["run_dir"],
    }


def run_eval(faults: list[str], repeats: int = 1):
    out_dir = RUNS / f"eval-{datetime.now():%Y%m%d-%H%M%S}"
    rows = []
    for fault in faults:
        for k in range(repeats):
            os.environ["LAB_FAULT"] = fault
            res = run_agent(DEFAULT_TASK, run_dir=out_dir / f"{fault}-{k + 1}")
            row = grade(fault, res)
            rows.append(row)
            print(json.dumps(row))
    os.environ["LAB_FAULT"] = "clean"

    lines = ["| scenario | caught | issues reported | claims ok / failed | turns | runs | cost $ |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['fault']} | {'yes' if r['caught'] else 'NO'} | "
                     f"{', '.join(r['reported']) or '-'} | {r['claims_ok']} / {r['claims_failed']} | "
                     f"{r['turns']} | {r['experiments']} | {r['cost_usd']:.2f} |")
    caught = sum(r["caught"] for r in rows)
    lines.append(f"\nCaught {caught}/{len(rows)}; total cost ${sum(r['cost_usd'] for r in rows):.2f}")
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("\n".join(lines))
