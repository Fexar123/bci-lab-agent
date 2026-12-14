"""Tool definitions exposed to the model and their handlers."""

from __future__ import annotations

from . import data
from .experiments import CHANNEL_SETS, PIPELINES, PROTOCOLS, Registry

ISSUE_CATEGORIES = ("non_eeg_channels", "dead_or_flat_channel", "train_test_leakage",
                    "label_problem", "other")


def _obj(props: dict, required=None) -> dict:
    return {"type": "object", "properties": props,
            "required": list(required or props), "additionalProperties": False}


TOOLS = [
    {
        "name": "inspect_dataset",
        "description": (
            "Measure one subject's preprocessed data (8-30 Hz, 0.5-2.5 s after the cue): channel "
            "names, trial counts per class and session, per-channel signal std in microvolts "
            "(median, 3 lowest, 3 highest), NaN count, and how many trials appear identically in "
            "both the training and the test session. Fast after the first call. Use it before "
            "trusting any accuracy for that subject."
        ),
        "strict": True,
        "input_schema": _obj({"subject": {"type": "integer", "description": "1-9"}}),
    },
    {
        "name": "run_experiment",
        "description": (
            "Train and score a left-vs-right-hand motor-imagery decoder on BCI Competition IV 2a. "
            "Returns per-subject accuracy, mean, std and a run_id you must cite. Pipelines: csp_lda "
            "(CSP + LDA), ts_lda (Riemannian tangent space + shrinkage LDA), mdm (minimum distance "
            "to Riemannian mean). Protocols: train_session1_test_session2 (the honest one) or "
            "cv5_both_sessions. channels: all (22 EEG) or ganglion4 (C3 Cz C4 CPz). Set "
            "shuffle_labels=true for a negative control: accuracy should then sit near 0.5. "
            "All 9 subjects take ~10-60 s."
        ),
        "strict": True,
        "input_schema": _obj({
            "pipeline": {"type": "string", "enum": list(PIPELINES)},
            "protocol": {"type": "string", "enum": list(PROTOCOLS)},
            "subjects": {"type": "array", "items": {"type": "integer"}},
            "fmin": {"type": "number", "description": "band low edge, Hz (default 8)"},
            "fmax": {"type": "number", "description": "band high edge, Hz (default 30)"},
            "window_start": {"type": "number", "description": "s after cue (default 0.5)"},
            "window_end": {"type": "number", "description": "s after cue (default 2.5)"},
            "channels": {"type": "string", "enum": list(CHANNEL_SETS)},
            "shuffle_labels": {"type": "boolean"},
            "seed": {"type": "integer"},
        }),
    },
    {
        "name": "compare_runs",
        "description": (
            "Paired comparison of two runs over their shared subjects: mean accuracy difference "
            "(a - b), how many subjects a wins, and a Wilcoxon signed-rank p-value. Required "
            "before claiming one setup is better than another."
        ),
        "strict": True,
        "input_schema": _obj({"run_a": {"type": "string"}, "run_b": {"type": "string"}}),
    },
    {
        "name": "submit_report",
        "description": (
            "Finish the task. Every number in claims must come from a run_id or a comparison; "
            "a separate program checks each one against the experiment log. List anything "
            "wrong with the data in data_issues (empty list if you found nothing)."
        ),
        "strict": True,
        "input_schema": _obj({
            "summary": {"type": "string", "description": "3-6 sentences for the researcher"},
            "claims": {"type": "array", "items": _obj({
                "statement": {"type": "string"},
                "kind": {"type": "string", "enum": ["run_accuracy", "difference"]},
                "run_ids": {"type": "array", "items": {"type": "string"}},
                "value": {"type": "number", "description": "accuracy or difference, 0-1 scale"},
                "subject": {"type": ["integer", "null"],
                            "description": "set for a single subject's accuracy; null for the mean"},
                "p_value": {"type": ["number", "null"]},
            })},
            "data_issues": {"type": "array", "items": _obj({
                "category": {"type": "string", "enum": list(ISSUE_CATEGORIES)},
                "subjects": {"type": "array", "items": {"type": "integer"}},
                "evidence": {"type": "string"},
            })},
            "recommendation": {"type": "string"},
        }),
    },
]


def dispatch(name: str, args: dict, reg: Registry) -> dict:
    if name == "inspect_dataset":
        s = int(args["subject"])
        if s not in data.SUBJECTS:
            raise ValueError("subject must be 1..9")
        reg.inspected.add(s)
        return data.inspect(s)
    if name == "run_experiment":
        spec = {
            "pipeline": args["pipeline"], "protocol": args["protocol"],
            "subjects": [int(s) for s in args["subjects"]],
            "fmin": float(args["fmin"]), "fmax": float(args["fmax"]),
            "t0": float(args["window_start"]), "t1": float(args["window_end"]),
            "channels": args["channels"], "shuffle_labels": bool(args["shuffle_labels"]),
            "seed": int(args["seed"]),
        }
        return reg.run(spec)
    if name == "compare_runs":
        return reg.compare(args["run_a"], args["run_b"])
    raise ValueError(f"unknown tool {name!r}")
