"""CLI: run | show | probe | eval."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

DEFAULT_TASK = (
    "How well does CSP+LDA decode left vs right hand imagery when trained on session 1 and "
    "tested on session 2 (all 9 subjects), and is the Riemannian ts_lda pipeline better? "
    "Give me numbers I can trust."
)


def main():
    ap = argparse.ArgumentParser(prog="lab_agent")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="ask the agent a question")
    r.add_argument("task", nargs="?", default=DEFAULT_TASK)
    r.add_argument("--effort", default="high")
    r.add_argument("--fault", default=None, help="inject a data fault (for demos)")
    s = sub.add_parser("show", help="print a run's trace")
    s.add_argument("run_dir", nargs="?", default=None)
    sub.add_parser("probe", help="no LLM: show what inspect_dataset sees under each fault")
    e = sub.add_parser("eval", help="planted-bug evaluation")
    e.add_argument("--repeats", type=int, default=1)
    e.add_argument("--faults", default="clean,eog_mixed,flat_channel,label_leak")
    a = ap.parse_args()

    if a.cmd == "run":
        if a.fault:
            os.environ["LAB_FAULT"] = a.fault
        from .agent import run_agent
        from .trace import show
        res = run_agent(a.task, effort=a.effort)
        show(Path(res["run_dir"]))
        print(json.dumps(res["report"], indent=2, ensure_ascii=False))
    elif a.cmd == "show":
        from .agent import RUNS
        from .trace import show
        d = Path(a.run_dir) if a.run_dir else max(p for p in RUNS.iterdir() if p.is_dir())
        show(d)
    elif a.cmd == "probe":
        from . import data
        for fault in data.FAULTS:
            os.environ["LAB_FAULT"] = fault
            info = data.inspect(1)
            print(f"{fault:<13} ch={info['n_channels']:<3} std_median={info['channel_std_uv']['median']:<6}"
                  f" lowest={info['channel_std_uv']['lowest'][0]} highest={info['channel_std_uv']['highest'][0]}"
                  f" dup={info['identical_trials_in_both_sessions']}")
    elif a.cmd == "eval":
        from evals.planted_bugs import run_eval
        run_eval(a.faults.split(","), a.repeats)


if __name__ == "__main__":
    main()
