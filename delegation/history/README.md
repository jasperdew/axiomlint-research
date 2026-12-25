# Does it matter who ranks the four inputs?

[Terminal protocol](LOCK.md) · [Data snapshot](dates.json) · [Prompts](measure.py) · [Crossed effects](contrasts.csv) · [Policy totals](policies.csv) · [Decision](decision.json)

We [fixed the rule](https://github.com/jasperdew/axiomlint-research/commit/1ac1138) after the version-number experiment and before retrieving dates. [Stimuli and prompts](https://github.com/jasperdew/axiomlint-research/commit/33b2f6c) precede inference. The [estimator](https://github.com/jasperdew/axiomlint-research/commit/9eca95e) was committed during measurement before reading model outcomes. This was the final scheduled stage, without additional exploration for a better result. These are internal records and a new test sample by the same investigators.

All 48 new projects passed the minimum-date rule. We used the [PyPI JSON API](https://docs.pypi.org/api/json/) only for public first-file upload timestamps. The snapshot retains unique UTC dates, source links and original response hashes. A release without files contributes no timestamp. The optional fetch module replaces the snapshot, so do not run it to reproduce the experiment. No package code was accessed. The archive is sufficient to recreate every task and label, but does not contain entire historical PyPI responses. The observation unit for uncertainty is a project. Bootstrapping projects preserves the two prompts, the authors and repeated dates within each project. Shared ecosystem and templates can still induce dependence.

The experiment crosses the ranking's author and rule within each target suite, preserving its actual answers and chosen operation. The two authors see identical calls. Each combination selects one input per four. The eight counterfactual inputs per date pair are measured without a score cutoff, and all are evaluated before offline policy comparison. The extra computational cost of obtaining a different model's scores is not included in the deployed single-author budget. The peer serves as a diagnostic control. No comparison implies an equal-cost production alternative. The two authors differ in model family, quantization and size. An interaction cannot identify which of those differences matters.

## Reproduction

Use the [main numerical environment](../README.md) with CPython 3.12. To reproduce everything from archived scores run the first command. The next two commands regenerate and audit only this phase.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m delegation.replay
python -m delegation.history.evaluate
python -m delegation.history.verify
```

To replace model scores, first install and verify the [same two pilot checkpoints and inference packages](../README.md). Leave the dates snapshot intact.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=9 OMP_NUM_THREADS=9 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m delegation.history.measure llama
python -m delegation.history.measure q15
```

Run the numerical commands afterward. Items include all prompts' input fields, margins, menu scores, selected operation, reference labels and inclusion probabilities. Policies report final accuracy, damage and repairs, with one shared binding per accessed suite. Project results keep every cluster. Contrasts subtract a comparator from the corresponding own-score policy for each author and their paired average. All outcomes are proportions. For ideal comparisons only the operation is supplied. The scalar check enumerates actual selections, all unique item records, corrections, regressions, project averages and contrasts. The full replay also reproduces intervals.

## Structural check after the decision

Run `python -m delegation.history.invariance` to verify the identity in Section 10. For every fixed date rule, every menu option is either always correct or always wrong across the four inputs. Equal-quota comparisons cancel this error term exactly. We found 34 reversed suites for Llama and six for Qwen. This diagnostic explains a design limitation. It was added after the fixed analyses and did not affect their thresholds.
