# Same answers, different reviews

[English paper](../paper/crossover.pdf) · [LaTeX](../paper/crossover.tex) · [Prior package analysis](../followup/MECHANISM.md)

The experiment holds an AI model's answers and confidence scores fixed. We change which four other test expectations compete with a focal suite of four for two checks. A successful review selects an incorrect expected Boolean value. A check is assumed to reveal the truth. We measured neither developer time nor real defects.

## Design and record

1. [Protocol](PROTOCOL.md) in [d3348ed](https://github.com/jasperdew/axiomlint-research/commit/d3348ed) set the hypotheses, sample sizes, stopping rules, controls and thresholds. [Planning](planning.csv) uses the already inspected development panel.
2. [Execution lock](LOCK.md) in [ed4dc18](https://github.com/jasperdew/axiomlint-research/commit/ed4dc18) followed measurement of the development bank and preceded focal extraction. [Deviations](DEVIATIONS.md) records the Exercism path repair and the unavailable Llama 1B matched estimate. [Initial coverage](coverage_initial.csv) is preserved. The first 1,040 records were unchanged.
3. [Secondary contrasts](CONTRASTS.md) were specified in [da77c19](https://github.com/jasperdew/axiomlint-research/commit/da77c19) during measurement before reading focal model results. These are internal Git records. There was no external registration.
4. [Archived measurements](https://github.com/jasperdew/axiomlint-research/commit/a5ff0e0) cover five checkpoints and 1,060 focal calls each, plus 576 development calls per checkpoint. The new panel has 48 constructed contracts, 60 functions in TheAlgorithms/Python, five Exercism tasks and eight functions across three packages. Seven of 136 candidate package archives were unavailable or ineligible. Only three packages supplied usable suites. Public examples can be ambiguous or familiar from training.
5. The common-suite, synthetic swap and common-item analyses, and the worked example on page 1, are exploratory. We began these after reading outcomes. No primary rule changed.

## What passed

Compared with local uncertainty, signed review selected **more focal mistakes** against mixed competitors than against unanimous ones. Both co-primary models passed the five-point and interval criteria. Restricting to suites with both correct and wrong predictions gave a different answer to **whether mistakes benefited more than correct calls**.

| Controlled outcome, percentage points | Llama 3.2 3B | Gemma 3 1B |
|---|---:|---:|
| Relative change in selection of errors | +25.6 [22.0, 29.4] | +26.1 [22.2, 29.9] |
| Excess change for errors over correct calls | +11.1 [5.2, 17.0] | −2.4 [−9.1, 4.1] |
| Precision gain over all 18,336 suite pairs | +11.5 | +2.7 |
| Precision gain with one slot per suite | +2.1 | −0.5 |

The joint selective-targeting criterion failed. The first two rows use a fixed bank of matched competitors and 95% contract bootstrap intervals. The last two use pairs drawn entirely from the new panel. The paired gain gap was 8.75 points [2.73, 14.77]. Sharing interactions equally assigns 5.81 points to allocation between functions and 2.95 to ranking within functions. Fixed quotas reduced the gap to 2.60 [−3.24, 8.45]. This interval extends beyond the specified ±5 point equivalence range. A quota is a separate policy intervention.

Holding answers fixed, Gemma gained in 1,846 of 2,000 schedules, lost in 91 and tied in 63. Llama 3B gained in every draw. Schedules share observations and measure sensitivity to grouping. They do not increase the sample size. Neither the rule for choosing a policy nor this experiment establishes a threshold for skipping independent verification.

## Reproduce from archived scores

Start at the repository root in a fresh checkout. Use CPython 3.12. After installing the pinned numerical libraries, the statistical pipeline needs no network, model weights or GPU. The verification command alone checks the archive. To test regeneration, run the entire block. It rewrites derived CSVs and paper fragments.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m crossover.planning
python -m crossover.analysis
python -m crossover.contrasts
python -m crossover.diagnose
python -m crossover.shared
python -m crossover.verify --compare
python -m crossover.tables
python -m unittest discover -s tests
git diff --exit-code -- paper/tables/cross_*.tex
```

The optional `--compare` flag requires Git and compares all eleven derived CSVs to HEAD, with absolute and relative tolerances of 1e-8. A clean checkout on the measurement machine reproduced the main and paired analyses from stored scores. This reused the numerical environment and is an internal reproducibility check. To rebuild the PDF, run `tectonic paper/crossover.tex` from the root. Tectonic can require a network connection on first use.

## Reproduce measurement from weights

Use a separate checkout with the same Python environment on a Linux CPU host with bfloat16 support. This stage downloads several GB, runs two concurrent workers and overwrites score files. Check each upstream model's license. Leave [sources.json](sources.json) in place to use the exact archived URLs, versions, exclusions and SHA-256 checks. No external package code is run during source extraction.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt transformers==4.52.4 tokenizers==0.21.4 safetensors==0.8.0
python -m crossover.models
sha256sum -c crossover/weights.sha256
python -m crossover.sources
python -m crossover.collect
git diff --exit-code -- crossover/frame.csv crossover/exercism.csv crossover/coverage.csv
bash crossover/measure.sh bank
bash crossover/measure.sh test
bash crossover/measure.sh supplement
```

Then run the statistical commands above starting at the thread limits. The measurement script uses nine CPU threads per worker for the bank and main panel and two per worker for the supplement. [Model revisions](models.py) include identifiers imported from [the previous manifest](../followup/download.py). Llama and Gemma use unpacked 4-bit MLX checkpoints. Qwen uses native weights cast to bfloat16. Check signs and near-ties before interpreting any numerical mismatch across hardware. Timing is machine-dependent. We repeated the first eight inputs of each of 15 runs, with no change of sign in 120 repeats.

## Data map

CSV probabilities and differences are fractions. Multiply differences by 100 for percentage points. Empty cells indicate unavailable estimates. Model keys are `llama` (3B), `gemma` (1B), `little` (Llama 1B), `q05` and `q15` (Qwen2.5-Coder 0.5B and 1.5B).

| Files | Unit and use |
|---|---|
| [Contracts](contracts.py), [frame](frame.csv), [supplement](exercism.csv), [coverage](coverage.csv) | Each uid identifies a specification and call. Four rows form a task. Clusters are contracts, files, exercises or packages. The extractor rebuilds prompt text under the ignored virtual environment from pinned archives. |
| bank, test and supplement CSV and JSON files per model | True logit minus False logit, input token count and uid. JSON records measurement conditions and repeat diagnostics. The [old bank](../followup/predicates.py) is only for matching and fitting. |
| [Matches](matches.csv), [units](units.csv), [effects](effects.csv), [omissions](omissions.csv) | Zero-based bank indices, per-suite conditional results, cluster-weighted summaries and domain deletions. The bank was unanimous on all Llama 1B calls. Its contrast is missing. |
| [Policies](policies.csv), [contrasts](contrasts.csv) | Two reviews per eight calls. Precision, allocation, ranking, fixed quotas, risk model and policy choice. Paired intervals delete all pairs touching the omitted contract or file. |
| [Draws](draws.csv), [regroup](regroup.csv) | Each draw covers 192 suites exactly once in 96 pools. The summary describes random schedules. |
| [Diagnostics](diagnostics.csv), [shared](shared.csv) | Exploratory swaps of sign pattern, magnitude and error map in that order, with 0 for Gemma and 1 for Llama. Common competition uses 101 mixed entries from both banks, with possible repeated tasks. Each model's margins are normalized by its own median absolute bank margin. The comparison makes all competitor margins positive while preserving magnitudes. Common-item estimates require at least one joint error and one jointly correct answer per suite. |

The primary bootstrap resamples contracts conditional on the fixed bank. Contracts reuse arguments within six domains. Interval coverage can suffer if clusters are dependent. Sparse public panels and multiple secondary comparisons limit generalization. See the [earlier study](../paper/verification.pdf) for the pilot, package evaluation and proposed human study.
