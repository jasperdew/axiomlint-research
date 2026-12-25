# AxiomLint Research

Which AI-generated test expectations deserve a human review first?

## When should an answer say it depends? · 25 December 2026

[English manuscript](paper/disclosure.pdf) · [LaTeX](paper/disclosure.tex) · [Dutch offline demo](disclosure/demo.html) · [Evidence and decision](disclosure/DECISION.md) · [Reproduction](disclosure/README.md) · [Literature](disclosure/LITERATURE.md)

**An invitation to disclose missing evidence changed the wording, but produced no clean warnings on unresolved questions.** Across 2,304 short replies to matched English and Dutch questions, both small models frequently said yes. Under the plain instruction, none of 220 incorrect yes/no openings on determined questions carried detected caution. A post-outcome check found that the stricter threshold alone located every error in the 218 eligible pairs. The design and affirmative bias explain that apparent success. The test does not measure intention or reader trust.

The demo illustrates a narrower intervention. When two feasible values lead to opposite decisions, a program shows both and asks for the missing fact. It requires a known rule and structured inputs. The prompt recommendation failed its predeclared criterion.

## When does a Python check help? · 25 December 2026

[English manuscript](paper/delegation.pdf) · [LaTeX](paper/delegation.tex) · [Decisions and limitations](delegation/DECISION.md) · [Protocols, code and data](delegation/README.md) · [Literature](delegation/LITERATURE.md)

**What matters most is which rule is being checked.** With one Python execution per four answers, ranking by the model's smallest output margin improved accuracy by 1.73 points for Llama 3B and 2.38 for Qwen Coder 1.5B over random checking on 480 new suites. The smaller model was inconclusive. The two primary models also performed better using the current rule's priorities than the opposite rule's priorities on identical published versions and on a separate set of upload dates.

**Can another model choose just as well?** On 48 held-out project histories Llama gained 4.04 points using its own priorities over Qwen's. Qwen's own advantage was −0.65 points with an interval spanning zero. The prespecified claim of an advantage for each author failed. A structural check shows why good targeting can coexist with an unreliable executable translation. This is a controlled test of binary expectations, with no inference to autonomous tool use or real defect detection.

## Can model outputs explain a review gain? · 25 December 2026

[Research paper](paper/attribution.pdf) · [LaTeX](paper/attribution.tex) · [Reproduction and audit tool](attribution/README.md) · [Frozen main protocol](attribution/PROTOCOL.md) · [Gemma follow-up](attribution/POLARITY_PLAN.md)

**An apparent gain can remain ambiguous after checking both queues.** On 384 new contracts Llama's signed rule lost 5.9 percentage points on average relative to local uncertainty. In 125 of its 154 winning pools the reviewed items still did not identify whether allocation or within-function selection dominated. The learned predictor failed its joint criterion. An exact audit resolved the explanation in 6.05 checks out of eight on average for Llama, counting the initial reviews.

Gemma answered True on all 1,536 generated calls. The main conditional comparison was unavailable for this model. In a separate locked follow-up, exchanging the order of two instructions changed all 768 choices under one mapping. The margin contrast did not meet its semantic discrimination criterion. Results from 98 public JSON schemas are descriptive. No unreviewed expectation is certified safe.

## Why do the models differ? · 25 December 2026

[New paper, Same answers, different reviews](paper/crossover.pdf) · [LaTeX](paper/crossover.tex) · [Protocol](crossover/PROTOCOL.md) · [Reproduction and data](crossover/README.md)

**Grouping alone can reverse a result.** We held five models' answers fixed and changed which functions competed for two checks. Across 2,000 schedules of the same 192 suites, signed review beat local uncertainty 1,846 times on Gemma 3 1B, lost 91 times and tied 63 times. Llama 3.2 3B gained in every schedule.

On all controlled suite pairs, 5.8 of the 8.8 percentage points separating the models' gains came from how reviews were divided between functions. In a separate matched experiment, both models' errors received more attention against mixed competitors. Only Llama 3B among the two primary models showed clear preferential selection of errors over correct answers. The joint criterion failed. The learned policy selector also missed its deployment criterion. These results concern review of Boolean test expectations.

## Transfer study · 25 December 2026

[English manuscript](paper/verification.pdf) · [LaTeX](paper/verification.tex) · [Reproduction and limitations](followup/README.md) · [Frozen protocol](followup/VALIDATION.md) · [Literature](followup/LITERATURE.md)

**Signed centering did not meet the replication criterion.** At a quarter-budget within 11 held-out Python packages, mean precision relative to local uncertainty changed by +15.2 percentage points on Llama 3.2 3B and −9.1 on Gemma 3 1B. A single review in one package changed both estimates substantially. An error predictor trained on development data did not reliably beat raw margin when routing remaining assertions for independent checks. Full peer replacement sometimes introduced more errors than it removed.

**Detecting a contradiction does not identify which answer is wrong.** On [144 controlled suites per model](followup/TRANSFER.md), the minimum absolute margin ranked residual risk better by point estimate than a trained six-feature predictor. We derive a [sharp lower bound](followup/PAIR_CHECK.md) on errors remaining across opposite contracts. Checking contradictions first improved the chance of finding an error somewhere in a pair. It gave no reliable gain on the original expectation. The from-weight replay of all 11,116 pilot decisions changed 42 signs and preserved the four main queue comparisons.

Try the label-free queue and independent random audit with a synthetic score file. No model or network is needed.

```bash
python3 -m followup.queue_cli followup/example.csv -k 2 --audit 2 --seed 108
python3 -m followup.alert followup/opposites.csv
```

The [reviewer study](followup/review/README.md) is a design with synthetic assignments only. No person-hour benefit or production safety is claimed.

## Original pilot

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
