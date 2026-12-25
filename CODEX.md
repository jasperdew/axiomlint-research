# AxiomLint Research | Publication brief

**25 December 2026 · Exploratory work · No public preregistration or independent replication yet**

## Assignment for a fresh session

Develop a reproducible empirical software testing paper. Find out whether the direction of Boolean predictions helps reviewers discover more wrong expectations than a simple measure of uncertainty relative to other tests of the same function. The immediate deliverable is a working evaluation on new development tasks, a stronger comparison and a frozen validation plan. Work through feasible experiments and document null results. This repository contains everything needed to reproduce the pilot.

Read the [working paper](paper/Paper-4-AxiomLint.md), [data dictionary and regeneration steps](METHODS.md), [chronological study log](paper/plan.md) and this addendum. The [original snapshot](https://github.com/jasperdew/axiomlint-research/tree/24813b091ffb100018a41e6cf7be9466ecadcad9) and PDF predate the local uncertainty comparison. Use this comparison when revising the abstract and Table 4.

### First run

Use Python 3.12 from the repository root. The analysis uses archived scores. No GPU or remote model calls are needed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests
python3 demo.py
python3 reproduce.py
python3 research/local_uncertainty.py --check
```

Expect 44 and 65 hits in the demo, R4 OK and four matched comparison rows. The core runner regenerates derived tables. Check the diff. Preserve the inputs, the original study log and every meaningful discrepancy. The extra command reads the two controls CSVs, recomputes the comparison and checks the [reference table](research/local_uncertainty.csv). Regenerating token scores is a separate, optional run.

## Evidence already available

Two small models made 11,116 constrained decisions, many on the same examples. For the main task there are 585 Boolean assertions across 141 functions. The model chose the expected Boolean of a given test. A hit is a chosen value that disagrees with the released label. No reviewer time or defects in production software were measured.

| Pilot question | Evidence and limitation | Trace |
|---|---|---|
| Can fixed answers hide useful scores? | Swapping label order changed 222/348 Qwen decisions and 151/348 Smol decisions. Qwen's within-function ranking stayed close at 0.802 and 0.789. | [Order](research/mbpp_results.csv) |
| What if the model never sees the contract? | Qwen ranking with the specification vs input alone was 78.9% vs 66.4% on MBPP and 71.4% vs 60.0% on HumanEval. The corresponding Smol gains were 6.0 and 1.6 percentage points, with intervals crossing zero. Input patterns and training overlap could explain some performance. | [Controls](research/control_results.csv) |
| Does the score reverse with the logic? | Original and complemented rankings averaged 53.9% and 51.7% for Qwen. A fixed ranking gets 50% by construction. Python negation improved joint accuracy, yet even the best strict joint result was below 25%. | [Logical reversal](research/symmetry_results.csv) and [syntax](research/syntax_tasks.csv) |
| Does a second model help? | On Qwen predictions, simple disagreement found 33.8 and 23.3 errors in expectation. Scoring Smol predictions with Qwen's centered scores instead found 72 and 43, ahead of Smol's own 56 and 38. Keep this stronger, more expensive baseline. | [Review policies](research/triage.csv) |
| Does the batch matter? | Qwen's centered classification changed triplet accuracy from 55.2% to 65.5% for mixed labels and from 59.7% to 50.8% for identical labels. This concerns classification. Review precision needs its own composition test. | [Sensitivity](research/sensitivity.py) |
| What about injected errors? | Flipping one gold answer per suite yielded 74.4% and 27.2% localization for Qwen. Keep this separate from naturally occurring prediction errors. | [Symmetry](research/symmetry.py) |
| Does it carry over to Java repair? | On 359 archived edits from 17 projects, review favored fixed lines in 54.3% and 47.1% of pairs. Both models rejected both candidates in every pair under the original wording. Length alone achieved 64.9%. Changing the prompt on 128 single-line edits shifted verdicts with little discrimination. Keep this boundary check in an appendix. | [Patch results](research/patch_results.csv) and [wording](research/polarity_results.csv) |

### Added comparison for the next manuscript

Let `s` be the True score minus the False score. Predict True when `s > 0`. Higher review scores come first. Means use only the tests of the same function. None of the rankings uses labels.

- Raw uncertainty uses `-abs(s)`.
- Local uncertainty uses `mean(abs(s)) - abs(s)`.
- The signed method uses `(s - mean(s)) * (1 - 2 * int(s > 0))`.

| Model | Benchmark | Constant predictions / functions | Reviews | Raw hits | Local hits | Signed hits | Signed minus local precision, pp [95% interval] |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen | MBPP | 95/116 | 87 | 44 | 58 | 65 | +8.05 [1.15, 17.24] |
| Qwen | HumanEval | 15/25 | 59 | 32 | 41 | 43 | +3.39 [−7.69, 14.29] |
| Smol | MBPP | 90/116 | 87 | 40 | 52 | 56 | +4.60 [−2.30, 12.64] |
| Smol | HumanEval | 22/25 | 59 | 27 | 35 | 38 | +5.08 [0.00, 10.34] |

These are separate queues at floor(N/4) reviews per benchmark. Their hits may cover different mistakes. Ties share the remaining capacity uniformly. The [comparison script](research/local_uncertainty.py) uses 10,000 paired function bootstrap draws with seed 10881 per group, recomputing the cutoff per draw. Intervals describe sensitivity to the observed tasks. The comparison was chosen after seeing results and has no multiplicity correction.

**Why the apparent gain shrinks.** Whenever every prediction for a function has the same sign convention, the signed and local scores are identical by substitution. For all-positive scores both equal mean(s) minus s. For all nonpositive scores both equal s minus mean(s). The remaining functions can still change allocation across the whole queue. A constant prediction is distinct from a constant gold label. The main new question is how much incremental value survives this stronger comparator on unseen projects.

## Experiments and decisions

1. **A1 · Model transfer.** Add a score adapter and tests before running two new model families with accessible token scores. Pick one stronger primary author and one replication model before evaluation. Record exact revisions, template, tokenizer, token boundaries, precision, seeds, resource use and missing scores. Check repeated measurements and ties.
2. **A2 · New tasks.** Start with roughly 30 new functions across at least three development projects. Record specification clarity, independent reference, duplicates, provenance, coverage, error rates and project variation. Simulate project and function sampling to size the final study for a five percentage point gain. The development sample establishes feasibility only. Reserve entire unseen projects for validation and exclude duplicates before scoring. Preserve the natural mix of singletons, homogeneous and mixed suites. Choose a fallback for singletons and a rule for projects with fewer than four tests before looking at outcomes.
3. **A3 · Generated tests.** Have an agent generate complete tests from requirements. Track malformed, ambiguous, duplicate, non-Boolean and unscorable tests in the denominator. Establish expected behavior from an independent specification or reference. Use two blinded reviewers for ambiguous cases when available. Keep model-authored inputs separate from the fixed-input experiment.
4. **A4 · When to escalate.** Hold the target test fixed and vary neighboring tests and equivalent specification wording. Evaluate whether label-free score dispersion, sign agreement and stability across subsets predict poor review performance. Fit any rule on development data only. Compare calling a second model or deterministic checker selectively with always calling it, at matched cost. Report coverage, errors avoided, unnecessary escalations and failures. This remains a hypothesis.
5. **A5 · Repository evaluation.** Select fresh public projects independently of results. Compare signed vs local uncertainty at a prespecified 25% budget within each project. Average precision equally over projects, pair outcomes and resample whole projects. Report model-specific results, exclusions and homogeneous-suite strata. Include random, raw margin, input-only, review spread across functions, second-model scores and available deterministic checks. Match costs for methods requiring extra calls.
6. **A6 · Reviewer study.** Prepare a randomized balanced design with unseen comparable tasks. Blind reviewers to method, avoid repeat exposure and record independently confirmed errors per person-hour, false alerts and context-switch time. Address human participation, consent and review requirements before recruitment. Until measured, describe simulated review counts only.

**Proposed decision rule.** Before validation, freeze the protocol, primary outcome, sample size, uncertainty method and stopping rule. Propose a gain of at least five additional confirmed errors per hundred reviews, a paired 95% lower bound above zero and a positive direction in a second model. If the gain is small or uncertain, report which simple comparison accounts for it and which suite compositions fail. Equivalence needs a prespecified margin and a sufficiently narrow interval. Do not select another winner on the evaluation set.

## Publication work

Check novelty against [Batch Calibration](https://arxiv.org/abs/2309.17249), [TOGLL](https://arxiv.org/abs/2405.03786), [Hossain et al.](https://arxiv.org/abs/2307.16023) and the paper's references. Search for new work on test filtering, oracle ranking and selective prediction. Compare inputs, labels, budgets, leakage risks and replication units paper by paper. The candidate contribution is the controlled comparison of review policies under changes in suite composition. Centering alone has prior art.

- **Week 1.** Build a claim-to-source table, test the score adapter, identify development projects and implement the strongest baselines.
- **Week 2.** Run the feasibility pilot, size the study and prepare a versioned protocol and data manifest. Keep prospective choices separate from this addendum.
- **Weeks 3–5.** Run the frozen evaluation if ready. Report all exclusions, deviations, uncertainty and negative results. Prepare the human study separately if reviewers are unavailable.
- **Weeks 6–8.** Revise the manuscript and regenerate its figures, tables and PDF from scripts. Consider ICSE, FSE, ISSTA or a software testing workshop according to the final contribution. Timing depends on data and independent review.

Implement and run feasible work in this repository. Add automated checks, exact reproduction instructions and a log of decisions. Use separate commits for protocol, measurements and manuscript revisions. Start with local CPU work and approved public data. If resources are missing, build and test the pipeline with clearly marked fixtures, identify the smallest remaining dependency and continue independent tasks. Request approval before paid compute, recruiting people or external submission. Keep private code out of the public record.

Before submission, check source rights, authorship, AI disclosure and venue rules for public repositories. Arrange independent reproduction from a clean checkout. Prepare a citable release with DOI and a submission-ready manuscript. Report what actually ran, what failed, what remains untested and the exact commands and commits for the next session.
