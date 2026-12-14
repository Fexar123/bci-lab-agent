"""The agent loop. Hand-written (no framework) so every step is visible and logged."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

from .experiments import Registry
from .tools import TOOLS, dispatch
from .trace import Tracer
from .verify import verify

MODEL = "claude-opus-5-5"
RUNS = Path(__file__).resolve().parents[1] / "runs"

SYSTEM = """\
You are the lab assistant of a one-person EEG brain-computer-interface project. The researcher \
gives you a question about decoding left- vs right-hand motor imagery on BCI Competition IV 2a \
(9 subjects, 22 EEG channels, 250 Hz, session 1 = training day, session 2 = test day).

How to work:
- Data first. Inspect the data of every subject you report on before you trust an accuracy. \
Know what clean data looks like: 22 EEG channel names, ~72 trials per class per session, channel \
std of a few to a few tens of microvolts, no trial shared between training and test sessions.
- Every headline number needs a negative control: rerun it with shuffle_labels=true. A control \
far from 0.5 means the evaluation leaks.
- Compare setups only through compare_runs, and say "no evidence of a difference" when p >= 0.05.
- Known reference: CSP+LDA, train session 1 -> test session 2, is around 0.75-0.82 mean \
accuracy on this dataset; subjects 2 and 5 are usually the weakest. A result far above that is a \
reason to look for a bug, not to celebrate. Small leaks barely move the mean, so do not rely on \
the accuracy alone to rule them out.
- If something in the data is wrong, report it in data_issues with the evidence, and say how it \
affects the numbers. Do not silently work around it.
- Be economical: one run per question, not parameter sweeps nobody asked for.
- Finish by calling submit_report. Every number in claims must be copied from a tool result; a \
separate program will check each one.
"""


def _blocks(content):
    text, thinking, calls = [], [], []
    for b in content:
        if b.type == "text":
            text.append(b.text)
        elif b.type == "thinking" and getattr(b, "thinking", ""):
            thinking.append(b.thinking)
        elif b.type == "tool_use":
            calls.append(b)
    return text, thinking, calls


def run_agent(task: str, *, client=None, model: str = MODEL, effort: str = "high",
              max_turns: int = 30, run_dir: Path | None = None) -> dict:
    if client is None:
        import anthropic
        client = anthropic.Anthropic()
    run_dir = run_dir or RUNS / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    tracer = Tracer(run_dir / "trace.jsonl")
    reg = Registry(run_dir / "experiments.jsonl")
    tracer.log("task", task=task, model=model, effort=effort)

    messages = [{"role": "user", "content": task}]
    report, verdict, reason, nudged = None, None, "max_turns", False
    turn = 0
    for turn in range(1, max_turns + 1):
        resp = client.beta.messages.create(
            model=model,
            max_tokens=16000,
            system=SYSTEM,
            tools=TOOLS,
            messages=messages,
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": effort},
            cache_control={"type": "ephemeral"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        tracer.add_usage(resp.usage)
        text, thinking, calls = _blocks(resp.content)
        tracer.log("model", turn=turn, stop_reason=resp.stop_reason, model=resp.model,
                   text=text, thinking=thinking,
                   usage={"input": resp.usage.input_tokens, "output": resp.usage.output_tokens})
        messages.append({"role": "assistant", "content": resp.content})

        if resp.stop_reason == "refusal":
            reason = "refusal"
            break
        if resp.stop_reason == "max_tokens":
            reason = "max_tokens"
            break
        if not calls:
            if nudged:
                reason = "no_report"
                break
            nudged = True
            messages.append({"role": "user", "content": "Please finish by calling submit_report."})
            continue

        results = []
        for call in calls:
            t = time.perf_counter()
            if call.name == "submit_report":
                report = call.input
                verdict = verify(report, reg)
                out, err = {"received": True, "verification": verdict}, False
            else:
                try:
                    out, err = dispatch(call.name, call.input, reg), False
                except Exception as e:  # the model sees the error and can fix its call
                    out, err = {"error": f"{type(e).__name__}: {e}"}, True
            ms = int((time.perf_counter() - t) * 1000)
            tracer.log("tool", turn=turn, name=call.name, input=call.input, output=out,
                       error=err, ms=ms)
            results.append({"type": "tool_result", "tool_use_id": call.id,
                            "content": json.dumps(out), "is_error": err})
        messages.append({"role": "user", "content": results})
        if report is not None:
            tracer.log("verify", result=verdict)
            reason = "report"
            break

    tracer.log("end", reason=reason, turns=turn, cost_usd=tracer.cost(), tokens=tracer.tokens,
               experiments=len(reg.runs))
    result = {"run_dir": str(run_dir), "reason": reason, "turns": turn, "report": report,
              "verification": verdict, "cost_usd": tracer.cost(), "experiments": len(reg.runs)}
    (run_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    return result
