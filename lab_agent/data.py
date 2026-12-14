"""BCI Competition IV 2a (left vs right hand imagery) with optional fault injection.

Faults simulate real bugs I have hit in EEG pipelines. The agent is never told which
fault is active; the eval harness sets it and checks whether the agent notices.

    clean         - correct loader
    eog_mixed     - 3 EOG (eye) channels silently loaded as EEG
    flat_channel  - electrode C3 dead (flat signal)
    label_leak    - half of the test session is copies of training trials
"""

from __future__ import annotations

import hashlib
import os
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BCI_DATA = Path(os.environ.get("BCI_DATA", ROOT.parent / "bci" / "data"))
CACHE = ROOT / ".cache"
for d in (CACHE / "epochs", CACHE / "home", CACHE / "mpl"):
    d.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MNE_DATA", str(BCI_DATA))
os.environ.setdefault("MNE_DATASETS_BNCI_PATH", str(BCI_DATA))
os.environ.setdefault("_MNE_FAKE_HOME_DIR", str(CACHE / "home"))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE / "mpl"))
warnings.filterwarnings("ignore", category=FutureWarning)

FAULTS = ("clean", "eog_mixed", "flat_channel", "label_leak")
SUBJECTS = tuple(range(1, 10))
CUE_S = 0.0  # MOABB annotations sit on the cue itself (stim channel marks trial start, 2 s earlier)
GANGLION4 = ("C3", "Cz", "C4", "CPz")


def active_fault() -> str:
    fault = os.environ.get("LAB_FAULT", "clean")
    if fault not in FAULTS:
        raise ValueError(f"unknown LAB_FAULT={fault!r}")
    return fault


def _sessions(subject: int):
    import mne
    from moabb.datasets import BNCI2014_001

    mne.set_log_level("ERROR")
    data = BNCI2014_001().get_data([subject])[subject]
    # one list of runs per session; runs are filtered and epoched separately (no edge artefacts)
    return [[data[sess][k] for k in sorted(data[sess], key=int)] for sess in sorted(data)]


def _epochs_run(raw, fault, fmin, fmax, t0, t1):
    import mne

    raw = raw.copy()
    if fault == "eog_mixed":
        raw.set_channel_types({ch: "eeg" for ch in raw.ch_names if ch.startswith("EOG")})
    raw.pick("eeg")
    raw.filter(fmin, fmax, method="iir", verbose="ERROR")
    events, ids = mne.events_from_annotations(raw, verbose="ERROR")
    if "left_hand" not in ids:
        return None
    want = {k: ids[k] for k in ("left_hand", "right_hand")}
    ep = mne.Epochs(raw, events, want, tmin=CUE_S + t0, tmax=CUE_S + t1,
                    baseline=None, preload=True, verbose="ERROR")
    X = ep.get_data(copy=True).astype(np.float32)
    y = (ep.events[:, 2] == want["right_hand"]).astype(int)  # 0 = left, 1 = right
    return X, y, list(ep.ch_names)


def _epochs(runs, fault, fmin, fmax, t0, t1):
    parts = [p for p in (_epochs_run(r, fault, fmin, fmax, t0, t1) for r in runs) if p]
    X = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    ch = parts[0][2]
    if fault == "flat_channel" and "C3" in ch:
        i = ch.index("C3")
        X[:, i, :] = np.random.default_rng(0).normal(0, 5e-8, X[:, i, :].shape)  # ~0.05 uV noise
    return X, y, ch


def load(subject: int, fmin=8.0, fmax=30.0, t0=0.5, t1=2.5):
    """Return (X_train, y_train, X_test, y_test, channel_names). X in volts."""
    fault = active_fault()
    key = f"s{subject}_{fmin}_{fmax}_{t0}_{t1}_{fault}"
    path = CACHE / "epochs" / f"{key}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=False)
        return z["Xa"], z["ya"], z["Xb"], z["yb"], [str(c) for c in z["ch"]]

    s1, s2 = _sessions(subject)
    Xa, ya, ch = _epochs(s1, fault, fmin, fmax, t0, t1)
    Xb, yb, _ = _epochs(s2, fault, fmin, fmax, t0, t1)
    if fault == "label_leak":
        n = len(yb) // 2
        rng = np.random.default_rng(subject)
        src = rng.choice(len(ya), size=n, replace=False)
        Xb[:n], yb[:n] = Xa[src], ya[src]
    np.savez(path, Xa=Xa, ya=ya, Xb=Xb, yb=yb, ch=np.array(ch))
    return Xa, ya, Xb, yb, ch


def _trial_hashes(X):
    return {hashlib.sha1(np.round(x * 1e7).astype(np.int32).tobytes()).hexdigest() for x in X}


def inspect(subject: int) -> dict:
    """Facts about one subject's data. Reports measurements, not verdicts."""
    Xa, ya, Xb, yb, ch = load(subject)
    X = np.concatenate([Xa, Xb])
    std_uv = X.std(axis=(0, 2)) * 1e6
    med = float(np.median(std_uv))
    order = np.argsort(std_uv)
    dup = len(_trial_hashes(Xa) & _trial_hashes(Xb))
    return {
        "subject": subject,
        "n_channels": len(ch),
        "channel_names": ch,
        "sampling_rate_hz": 250.0,
        "samples_per_trial": int(X.shape[2]),
        "trials": {
            "session1_train": {"left": int((ya == 0).sum()), "right": int((ya == 1).sum())},
            "session2_test": {"left": int((yb == 0).sum()), "right": int((yb == 1).sum())},
        },
        "channel_std_uv": {
            "median": round(med, 2),
            "lowest": [[ch[i], round(float(std_uv[i]), 2)] for i in order[:3]],
            "highest": [[ch[i], round(float(std_uv[i]), 2)] for i in order[-3:][::-1]],
        },
        "nan_values": int(np.isnan(X).sum()),
        "identical_trials_in_both_sessions": dup,
    }
