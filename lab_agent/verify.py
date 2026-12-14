"""Deterministic checks on the agent's final report. No LLM involved.

The model writes the report; this code decides whether its numbers are real.
"""

from __future__ import annotations

from .experiments import Registry

TOL = 0.006  # rounding slack on a 0-1 scale


def _norm(v: float) -> float:
    return v / 100 if v > 1.0 else v


def verify(report: dict, reg: Registry) -> dict:
    checks = []
    for i, c in enumerate(report.get("claims", [])):
        ids, val = c.get("run_ids", []), _norm(float(c.get("value", 0)))
        status, why = "ok", ""
        unknown = [r for r in ids if r not in reg.runs]
        if unknown:
            status, why = "fail", f"unknown run ids {unknown}"
        elif c["kind"] == "run_accuracy":
            if len(ids) != 1:
                status, why = "fail", "run_accuracy needs exactly one run id"
            else:
                run, subj = reg.runs[ids[0]], c.get("subject")
                if subj is None:
                    real = run["mean_accuracy"]
                elif str(subj) in run["per_subject"]:
                    real = run["per_subject"][str(subj)]["accuracy"]
                else:
                    real = None
                    status, why = "fail", f"subject {subj} not in {ids[0]}"
                if real is not None and abs(real - val) > TOL:
                    status, why = "fail", f"claimed {val:.4f}, log says {real:.4f}"
        else:  # difference
            if len(ids) != 2:
                status, why = "fail", "difference needs two run ids"
            else:
                cmp = next((x for x in reg.comparisons
                            if {x["run_a"], x["run_b"]} == set(ids)), None)
                if cmp is None:
                    status, why = "fail", "no compare_runs for this pair"
                else:
                    real = cmp["mean_difference_a_minus_b"]
                    if abs(abs(real) - abs(val)) > TOL:
                        status, why = "fail", f"claimed {val:+.4f}, log says {real:+.4f}"
                    elif c.get("p_value") is not None and abs(c["p_value"] - cmp["wilcoxon_p"]) > 0.01:
                        status, why = "fail", f"claimed p={c['p_value']}, log says {cmp['wilcoxon_p']}"
        checks.append({"claim": i, "statement": c.get("statement", ""), "status": status, "why": why})

    warnings = []
    used = {s for r in reg.runs.values() for s in r["spec"]["subjects"]}
    skipped = sorted(used - reg.inspected)
    if skipped:
        warnings.append(f"accuracies reported for subjects never inspected: {skipped}")
    real_runs = [r for r in reg.runs.values() if not r["spec"]["shuffle_labels"]]
    if real_runs and not any(r["spec"]["shuffle_labels"] for r in reg.runs.values()):
        warnings.append("no shuffled-label control was run")
    for r in reg.runs.values():
        if r["spec"]["shuffle_labels"] and abs(r["mean_accuracy"] - 0.5) > 0.08:
            warnings.append(f"{r['run_id']}: shuffled-label control at {r['mean_accuracy']:.3f}, "
                            "far from chance - possible leakage")
    return {
        "claims_ok": sum(c["status"] == "ok" for c in checks),
        "claims_failed": sum(c["status"] == "fail" for c in checks),
        "checks": checks,
        "warnings": warnings,
    }
