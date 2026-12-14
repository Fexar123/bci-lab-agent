"""Offline test of the loop, tools and verifier with a scripted fake model (no API calls).

    python -m tests.test_offline
"""

import os
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

os.environ["LAB_FAULT"] = "clean"

from lab_agent.agent import run_agent  # noqa: E402

RUN = dict(pipeline="csp_lda", protocol="train_session1_test_session2", subjects=[1, 3, 7, 8, 9],
           fmin=8, fmax=30, window_start=0.5, window_end=2.5, channels="all", seed=0)


def usage():
    return NS(input_tokens=100, output_tokens=50, cache_creation_input_tokens=0,
              cache_read_input_tokens=0)


def call(i, name, args):
    return NS(type="tool_use", id=f"t{i}", name=name, input=args)


class FakeClient:
    """Plays back a fixed script; the last step reads the real accuracy from the trace."""

    def __init__(self, claimed_offset):
        self.step, self.off = 0, claimed_offset
        self.beta = NS(messages=NS(create=self.create))

    def create(self, **kw):
        self.step += 1
        msgs = kw["messages"]
        if self.step == 1:
            blocks = [call(i, "inspect_dataset", {"subject": s}) for i, s in enumerate(RUN["subjects"])]
        elif self.step == 2:
            blocks = [call(10, "run_experiment", {**RUN, "shuffle_labels": False}),
                      call(11, "run_experiment", {**RUN, "shuffle_labels": True})]
        else:
            import json
            res = json.loads(msgs[-1]["content"][0]["content"])
            acc = res["mean_accuracy"] + self.off
            blocks = [call(20, "submit_report", {
                "summary": "test", "recommendation": "test", "data_issues": [],
                "claims": [{"statement": "csp_lda mean accuracy", "kind": "run_accuracy",
                            "run_ids": ["exp-001"], "value": acc, "p_value": None,
                            "subject": None},
                           {"statement": "subject 1 accuracy", "kind": "run_accuracy",
                            "run_ids": ["exp-001"], "value": res["per_subject"]["1"]["accuracy"],
                            "p_value": None, "subject": 1}]})]
        return NS(content=[NS(type="text", text=f"step {self.step}")] + blocks,
                  stop_reason="tool_use", usage=usage(), model="fake")


def check(offset, expect_fail):
    d = Path(tempfile.mkdtemp())
    try:
        res = run_agent("test", client=FakeClient(offset), run_dir=d / "run")
        v = res["verification"]
        print(f"offset={offset:+.2f}: reason={res['reason']} ok={v['claims_ok']} "
              f"failed={v['claims_failed']} warnings={v['warnings']}")
        assert res["reason"] == "report"
        assert v["claims_failed"] == (1 if expect_fail else 0)
        assert v["claims_ok"] == (1 if expect_fail else 2)  # per-subject claim always passes
        assert v["warnings"] == []
    finally:
        shutil.rmtree(d)


if __name__ == "__main__":
    check(0.0, expect_fail=False)   # honest number passes
    check(0.05, expect_fail=True)   # inflated number is caught
    print("offline tests passed")
