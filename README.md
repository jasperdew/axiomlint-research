# AxiomLint Research

Which AI-generated test expectations deserve a human review first?

This repository measures how well two small code assistants identify mistakes in their own Boolean test predictions. It includes a review-queue demo, numerical outputs from 11,116 constrained model decisions, a separate check on 359 historical Java edits, and a working paper.

[Read the paper](paper/Paper-4-AxiomLint.md) · [PDF](paper/Paper-4-AxiomLint.pdf) · [Methods and sources](METHODS.md) · [Study log](paper/plan.md)

## Research handoff · 25 December 2026

[Start here for the findings, replication instructions and six follow-up experiments](CODEX.md) · [Additional results](research/local_uncertainty.csv)

On Qwen, local uncertainty alone finds 58 and 41 errors at the same budgets. The signed method adds seven and two hits respectively. The HumanEval interval for this gain includes zero. This exploratory comparison was added after the working paper.

## Try the queue

Run from the repository root with Python 3.12. The demo reads the checked-in scores using only the standard library.

```bash
python3 demo.py
python3 demo.py --benchmark he --budget 59
python3 demo.py --model smol --budget 25
```

| Qwen test set | Review budget | Errors found by low confidence | Errors found by within-function scores |
|---|---:|---:|---:|
| MBPP | 87 | 44 | 65 |
| HumanEval | 59 | 32 | 43 |

The score compares an assertion with other inputs to the same function. The demo uses gold labels only to evaluate the resulting review order. Ties are shared uniformly. These are simulated reviews of model predictions. The method cannot establish that the remaining tests are correct.

![Ranking with and without a specification](paper/mbpp.png)

## Reproduce the analysis

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests
python3 reproduce.py
python3 research/local_uncertainty.py --check
```

The analysis runs on CPU and requires no network after installation. It rewrites derived tables in [research](research/) and checks key results. See [METHODS.md](METHODS.md) for the optional model runs and benchmark provenance.

## What to challenge

The test groups were selected to contain both labels. On homogeneous HumanEval triplets the accuracy of the centered decision rule fell from 59.7% to 50.8%. Direct judgments also struggled on real Java edit pairs. A good next test would compare review policies on newly written functions, including uniform test suites, and measure independently verified mistakes per hour.

This is exploratory, AI-assisted work awaiting independent review. Please include the task or project ID, model revision, comparison method, and a minimal reproduction when reporting a discrepancy. Keep private source code out of public issues.
