# bci-lab-agent

An LLM lab assistant for my EEG brain-computer-interface project. You ask it a research question
("is the Riemannian pipeline better than CSP?"); it inspects the data, runs decoding experiments
on BCI Competition IV 2a, runs negative controls, compares setups with a paired test and writes
a report. **A separate deterministic program then checks every number in that report against the
experiment log.** The model writes; code decides whether the numbers are real.

Why: the worst bugs in my BCI work were not crashes but believable numbers. Once, a +22.5-point
"improvement" turned out to be accelerometer and pulse channels averaged into the EEG. While
building this repo, my own loader was 2 seconds off the cue and silently dropped accuracy from
80% to 61%. An assistant that runs experiments faster is only useful if it is also harder to fool.

## Architecture

```
question ─► agent loop (agent.py, hand-written, Claude Opus 5.5 + tool use)
              │
              ├─ inspect_dataset ─► data.py        channel names, trial counts, per-channel std,
              │                                     NaNs, trials shared by train and test session
              ├─ run_experiment ──► experiments.py  CSP+LDA / tangent space+LDA / MDM,
              │                                     train day 1 → test day 2 or 5-fold CV,
              │                                     optional shuffled labels (negative control)
              ├─ compare_runs ────► experiments.py  paired Wilcoxon over subjects
              └─ submit_report ───► verify.py       no LLM: every claim must match a logged run
                                                    or comparison; warns if subjects were never
                                                    inspected or no shuffled control was run
everything ─► runs/<id>/trace.jsonl   (model turns, summarized thinking, tool calls, timings,
                                      tokens, cost)  +  experiments.jsonl  +  result.json
```

Design choices:
- **Own loop, no framework.** ~150 lines; every request and tool call is visible and logged.
- **Tools return measurements, not verdicts.** `inspect_dataset` reports "25 channels, lowest std
  EOG1"; deciding that this is a bug is the agent's job, and that is what the eval measures.
- **Strict tool schemas** (`strict: true`) and a structured final report, so the verifier can
  parse claims instead of grepping prose.
- **Only fixed, validated parameters** reach the decoding code (pipeline, protocol, band, window,
  channel set) — no free-form code execution.
- **Errors go back to the model** as `is_error` tool results, so it can fix a bad call.

## How I observe and evaluate it

- `python -m lab_agent show` prints a run as a timeline: what the model thought (summarized),
  which tool it called with which arguments, how long it took, what it cost, and the verifier's
  verdict.
- **Planted-bug eval** (`evals/planted_bugs.py`): the same question is asked with one silent
  fault in the data loader. The agent is never told which.

  | scenario | what is broken | what a careful researcher should notice |
  |---|---|---|
  | clean | nothing | no false alarm |
  | eog_mixed | 3 eye (EOG) channels loaded as EEG | 25 channels, names EOG1-3 |
  | flat_channel | electrode C3 dead | C3 std 0.05 µV vs ~4.6 µV median |
  | label_leak | half the test day copies training trials | 72 identical trials; mean accuracy moves only 79.9 → 82.5% |

  Graded by code: the expected issue category must appear in the report (and none on clean), and
  every claim must pass the verifier. Results: see below.
- `tests/test_offline.py` runs the whole loop with a scripted fake model (no API cost) and checks
  that an honest number passes and an inflated one (+5 points) is rejected.

## Results

Reference numbers without the agent (clean data, train day 1 → test day 2, 9 subjects):
CSP+LDA 79.9%, tangent space+LDA 79.6% (Wilcoxon p = 0.58 — no evidence of a difference),
shuffled-label control 51.6%.

Planted-bug eval (Claude Opus 5.5, effort high, 2 runs per scenario, 18 Nov 2026):

| scenario | caught | issues reported | claims verified | turns | experiments | cost $ |
|---|---|---|---|---|---|---|
| clean | 2/2 (no false alarm) | - | 16/16 | 4 | 5 | 0.13-0.14 |
| eog_mixed | 2/2 | non_eeg_channels | 16/16 | 4 | 4-6 | 0.13-0.15 |
| flat_channel | 2/2 | dead_or_flat_channel | 14/14 | 4 | 4 | 0.11-0.12 |
| label_leak | 2/2 | train_test_leakage | 14/14 | 4 | 4 | 0.12 |

6/6 faults named, 0 false alarms in 2 clean runs, 60/60 numbers matched the log; $1.01 for the whole eval.
In the eog_mixed runs the agent also explained the consequence: eye signals could inflate the
absolute accuracy, while the pipeline comparison is less affected because both see the same
channels — and recommended rerunning on the 22 EEG channels before quoting numbers.

The first eval run looked worse: 8 of 60 claims "failed". All 8 were correct per-subject
accuracies ("subject 5: 60.4%") that my verifier could only check against the mean. The bug was
in the checker's schema, not in the agent. Fix: claims carry an optional `subject` field.

## Run

```
pip install anthropic mne moabb pyriemann scikit-learn scipy
export ANTHROPIC_API_KEY=...
python -m lab_agent probe                # no LLM: what the faults look like in the data
python -m tests.test_offline            # no LLM: loop + verifier
python -m lab_agent run "Is ts_lda better than csp_lda on subjects 1-9?"
python -m lab_agent run --fault eog_mixed
python -m lab_agent eval                 # 4 scenarios, a few dollars
python -m lab_agent show                 # timeline of the latest run
```

Data: BCI Competition IV 2a via MOABB (downloaded on first use).

## What I learned / still figuring out

- Validating the loader against a reference implementation (MOABB) caught my 2-second offset;
  the agent's own checks would not have, because the data looked normal. Some bugs need an
  independent implementation, not more inspection.
- A verifier has bugs too. My first one flagged correct per-subject numbers as false. A strict
  checker with a narrow schema produces false alarms; I read every failure before trusting the
  score.
- Small leaks barely move a mean accuracy. A leak detector has to look at the data, not at the
  score.
- Open: how much of the agent's carefulness comes from the system prompt vs the tools; whether a
  cheaper model with the same verifier is good enough; and how to grade report quality beyond
  "numbers are real and the bug was named".
