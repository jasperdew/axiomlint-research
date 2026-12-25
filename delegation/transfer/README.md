# Does targeting transfer?

[Design and stopping rule](LOCK.md) · [Pilot-based sizing](power.csv) · [Sampler](tasks.py) · [Prompts](measure.py) · [Analysis](evaluate.py) · [Independent arithmetic](verify.py)

The [decision rule](https://github.com/jasperdew/axiomlint-research/commit/510cf75) and [sampling code](https://github.com/jasperdew/axiomlint-research/commit/4dafdeb) precede scoring. The [analysis implementation](https://github.com/jasperdew/axiomlint-research/commit/c6270c5) was committed during the first inference run before the join to outcomes. These Git commits document sequencing within this project. They are not an external preregistration. The two primary checkpoints are Llama 3.2 3B Instruct and Qwen2.5-Coder 1.5B Instruct. The smaller Qwen2.5-Coder 0.5B Instruct is held out from the routing pilot only.

## Data

* [Unicode 15.0.0 conformance data](https://www.unicode.org/Public/15.0.0/ucd/NormalizationTest.txt) under the [Unicode license](UNICODE-LICENSE.txt). Sample distinct source sequences of up to four code points. Compare column 1 with columns 2 through 5 for NFC, NFD, NFKC and NFKD respectively. Python independently normalizes the source through its Unicode 15 database. These two pathways share a standard and potentially upstream data. No claim of independent implementations of the Unicode standard.
* [CPython v3.12.0](https://github.com/python/cpython/tree/v3.12.0) under the [PSF terms](CPYTHON-LICENSE.txt). Only file names from the tagged archive are used. Each word fragment is taken from a uniformly chosen path in the suite. Prefix and suffix rules take the corresponding end of the string. The other rules take a random contiguous substring. The reference checks offsets character by character. The executor uses Python string operations. This is a new task built on public paths. It does not evaluate the correctness of CPython.
* Generated calendar tasks use a date within 10,000 days starting in 1999, plus four distinct offsets between minus and plus 16 days. A separate Gregorian ordinal formula checks the datetime operations. Month is compared within year.

Within each block of 16 suites all sixteen combinations of operation and correct menu position appear once. One independent context supplies a binding per suite even when wording repeats. The scorer sees the rule in words. Only the binding prompt sees the possible operations. The option order and text are frozen across authors. The primary author and its tool adapter can share errors. A correct binding is a diagnostic control.

## Reproduce from archived scores

Start in the repository root under CPython 3.12 with the [numerical setup](../README.md). No weights or downloads are needed. Do not use Python optimization flags because checks are assertions. Only run stages present in the archive. Phase 1 has 64 suites per domain. The second raw batch, if reached, has 96 per domain. Suffix 2 on derived summaries means the pooled final analysis.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m delegation.power
for phase in 1 2
do
  test -f "delegation/transfer/cases_${phase}.csv" || break
  python -m delegation.transfer.evaluate "$phase"
  python -m delegation.transfer.verify "$phase"
done
python -m delegation.transfer.tables
python -m delegation.transfer.challenge
python -m unittest discover -s tests
```

All derived tables use proportions. Differences are percentage points after multiplying by 100. Last decimal places can vary with platform. Files named after a model are its direct, reverse, review and binding scores plus a JSON run record with time, counts, token IDs and first-batch stability. Missing secondary scores are unsampled by design. Four copies of the binding in the score file refer to one prompt. Cases give the full stimuli and intended labels. Items add model scores, selection probabilities, executed results and forecasts. Policies give resource counts, fixes, regressions and expected final accuracy. Panels include prevalence, constant suites, translation and reverse-order diagnostics. Contrasts subtract each comparator from margin selection with the same model binding, except ideal_random (both bindings supplied), tool_error_targeting (ideal edge minus observed edge) and failure_random (expected edge under 10% independent non-return). Decisions apply the locked rule. The independent replay reconstructs picks, ties and all 45 policy totals from the archived data and checks point contrasts by domain. The main script recomputes intervals.

The call-only baseline fits ridge regression with penalty one and unpenalized intercept to the pilot's signed change in correctness. Features are call length and counts of digits, letters, hyphens, spaces, unique characters, commas and uppercase characters. Training-set standardization uses population variance. Constant columns receive scale one. Forecasts are rounded to 12 decimals before ranking. No transfer labels are used to refit. Qwen 0.5B uses the mean training response of the two larger authors. Extrapolation beyond numeric lists is a weak baseline. Neither the fitted value nor a raw logit difference is interpreted as a calibrated probability.

## Regenerate sources and scores

Use the weight instructions for the [pilot](../README.md) with the additional checkpoint q05. Source checksums are embedded in tasks.py. The model cache and both source files belong under .venv. Only use the loop on a machine provisioned for inference. Replaying a completed study does not grant permission to expand it.

```bash
curl -fLsS https://www.unicode.org/Public/15.0.0/ucd/NormalizationTest.txt -o .venv/normalization.txt
curl -fLsS https://codeload.github.com/python/cpython/tar.gz/refs/tags/v3.12.0 -o .venv/cpython.tgz
python -m crossover.models llama q15 q05
grep -E '/(llama|q15|q05)/' crossover/weights.sha256 | sha256sum -c -
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=9 OMP_NUM_THREADS=9 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for phase in 1 2
do
  test -f "delegation/transfer/cases_${phase}.csv" || break
  python -m delegation.transfer.evaluate prepare "$phase" || exit 1
  for model in llama q15 q05
  do
    python -m delegation.transfer.measure "$model" "$phase" || exit 1
  done
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m delegation.transfer.evaluate "$phase" || exit 1
  python -m delegation.transfer.verify "$phase" || exit 1
  grep -q '"decision": "continue"' "delegation/transfer/decision_${phase}.json" || break
done
```

## Conditional answer controls

The [extra control](CHALLENGE.md) was fixed before reading batch two and run only after the original gate passed. The [implementation](challenge.py) trains the sign-only rule on 192 first-batch suites and evaluates it on the other 288. The [contrasts](challenge.csv) use the second batch only, accounting for shared passage through the pooled gate as a limitation. The [panel counts](challenge_panels.csv) and [decision](challenge.json) keep all models, even the near-zero result on the smaller checkpoint. Same is the within-answer component and Between is the residual versus uniform. Their sum recovers the uniform contrast on the same batch. This is a falsification check on selected data, not a second independent replication.
