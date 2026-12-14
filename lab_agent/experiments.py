"""Experiment runner + registry. Every number the agent may cite lives here."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import data

PIPELINES = ("csp_lda", "ts_lda", "mdm")
PROTOCOLS = ("train_session1_test_session2", "cv5_both_sessions")
CHANNEL_SETS = ("all", "ganglion4")


def _pipeline(name: str):
    import mne
    from mne.decoding import CSP

    mne.set_log_level("ERROR")
    from pyriemann.classification import MDM
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    from sklearn.pipeline import make_pipeline

    if name == "csp_lda":
        return make_pipeline(CSP(n_components=6, reg="ledoit_wolf", log=True), LDA())
    if name == "ts_lda":
        return make_pipeline(Covariances("oas"), TangentSpace(), LDA(solver="lsqr", shrinkage="auto"))
    if name == "mdm":
        return make_pipeline(Covariances("oas"), MDM())
    raise ValueError(f"unknown pipeline {name!r}; choose from {PIPELINES}")


def _accuracy(spec: dict, subject: int) -> tuple[float, int]:
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    Xa, ya, Xb, yb, ch = data.load(subject, spec["fmin"], spec["fmax"], spec["t0"], spec["t1"])
    if spec["channels"] == "ganglion4":
        idx = [ch.index(c) for c in data.GANGLION4 if c in ch]
        Xa, Xb = Xa[:, idx], Xb[:, idx]
    rng = np.random.default_rng(spec["seed"] + subject)
    if spec["protocol"] == "train_session1_test_session2":
        if spec["shuffle_labels"]:
            ya = rng.permutation(ya)
        acc = _pipeline(spec["pipeline"]).fit(Xa, ya).score(Xb, yb)
        return float(acc), int(len(yb))
    X, y = np.concatenate([Xa, Xb]), np.concatenate([ya, yb])
    if spec["shuffle_labels"]:
        y = rng.permutation(y)
    cv = StratifiedKFold(5, shuffle=True, random_state=spec["seed"])
    return float(cross_val_score(_pipeline(spec["pipeline"]), X, y, cv=cv).mean()), int(len(y))


@dataclass
class Registry:
    """Append-only log of experiments and comparisons for one agent session."""

    path: Path
    runs: dict = field(default_factory=dict)
    comparisons: list = field(default_factory=list)
    inspected: set = field(default_factory=set)

    def _write(self, record: dict):
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def run(self, spec: dict) -> dict:
        if spec["pipeline"] not in PIPELINES:
            raise ValueError(f"pipeline must be one of {PIPELINES}")
        if spec["protocol"] not in PROTOCOLS:
            raise ValueError(f"protocol must be one of {PROTOCOLS}")
        if spec["channels"] not in CHANNEL_SETS:
            raise ValueError(f"channels must be one of {CHANNEL_SETS}")
        if not (1 <= spec["fmin"] < spec["fmax"] <= 45):
            raise ValueError("need 1 <= fmin < fmax <= 45 Hz")
        if not (0 <= spec["t0"] < spec["t1"] <= 4):
            raise ValueError("need 0 <= window_start < window_end <= 4 s after the cue")
        subjects = sorted(set(spec["subjects"]))
        if not subjects or any(s not in data.SUBJECTS for s in subjects):
            raise ValueError("subjects must be a non-empty subset of 1..9")

        t = time.perf_counter()
        per_subject = {}
        for s in subjects:
            acc, n = _accuracy(spec, s)
            per_subject[str(s)] = {"accuracy": round(acc, 4), "n_test_trials": n}
        accs = np.array([v["accuracy"] for v in per_subject.values()])
        run_id = f"exp-{len(self.runs) + 1:03d}"
        result = {
            "run_id": run_id,
            "spec": {**spec, "subjects": subjects},
            "per_subject": per_subject,
            "mean_accuracy": round(float(accs.mean()), 4),
            "std_accuracy": round(float(accs.std()), 4),
            "chance_level": 0.5,
            "seconds": round(time.perf_counter() - t, 1),
        }
        self.runs[run_id] = result
        self._write({"type": "run", **result})
        return result

    def compare(self, a: str, b: str) -> dict:
        from scipy.stats import wilcoxon

        if a not in self.runs or b not in self.runs:
            raise ValueError(f"unknown run id; known: {sorted(self.runs)}")
        ra, rb = self.runs[a]["per_subject"], self.runs[b]["per_subject"]
        common = sorted(set(ra) & set(rb), key=int)
        if len(common) < 5:
            raise ValueError("need at least 5 shared subjects for a paired test")
        da = np.array([ra[s]["accuracy"] for s in common])
        db = np.array([rb[s]["accuracy"] for s in common])
        diff = da - db
        p = 1.0 if np.allclose(diff, 0) else float(wilcoxon(da, db).pvalue)
        result = {
            "run_a": a, "run_b": b, "subjects": [int(s) for s in common],
            "mean_difference_a_minus_b": round(float(diff.mean()), 4),
            "subjects_where_a_better": int((diff > 0).sum()),
            "wilcoxon_p": round(p, 4),
        }
        self.comparisons.append(result)
        self._write({"type": "comparison", **result})
        return result
