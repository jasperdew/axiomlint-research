# When does a Python check help?

[Report](../paper/delegation.pdf) · [LaTeX](../paper/delegation.tex) · [Research map](LITERATURE.md) · [Sequential plan](PLAN.md) · [Pilot design](PILOT.md) · [Diagnostics](CHECKS.md)

## The question

If only one of four test expectations can be recomputed, should we check the answer about which the model is least certain? For a given answer the benefit is one if the tool fixes it, zero if correctness is unchanged and minus one if a correct answer is lost. We evaluate final answers and charge for all attempts. We compare the same author under the same budget with the same execution backend. This is inference-time routing on stored margins. No checkpoint is trained and no code supplied by a model is executed.

A separate [decision record](DECISION.md) states the result and which follow-on work the evidence supports.

## Study timeline

1. [Screen lock](https://github.com/jasperdew/axiomlint-research/commit/05f7191) before computing the new equal-panel comparison. All older data were previously seen. The three panels are equally weighted, regardless of sample size. Each original four-call suite receives one check. For reproducibility the random seeds are 81035, 81036 and 81037 for the three bootstrap strata. Llama and Qwen qualified. Gemma did not.
2. [Pilot criteria](https://github.com/jasperdew/axiomlint-research/commit/7debdcf) and [input manifest and adapters](https://github.com/jasperdew/axiomlint-research/commit/38185c9) before any new model results. The intended comparison is in the manifest as a reference. Direct, review and request prompts contain only the natural-language specification and single input, plus the proposed answer for review and request. The binding prompt sees no test inputs or direct predictions. It has a four-option list of operators and a description of the statistic.
3. [Analysis and extra controls](https://github.com/jasperdew/axiomlint-research/commit/ecdcc46) and [independent replay](https://github.com/jasperdew/axiomlint-research/commit/c3a821a) during inference, before reading new outcomes. Internal Git record only. All answers are available to the experimenter for paired evaluation. The router sees the four direct margins, prompt lengths or request scores according to policy, without tool outputs or reference labels.
4. Measurement first scores 512 calls per author. Separate contexts produce 128 operator choices, 512 self-reviews and 512 help requests per author. All choices use deterministic single-token completions. Python actually executes both possible pathways on each call after prediction. Deployment counts are simulated by replaying the chosen policy. The always-executed arm reuses the same operator choice across four calls. The correct-binding arm uses the operator supplied in the task definition. A second implementation recomputes labels from the list with explicit loops. This checks execution against the task definition, without providing an independent human interpretation of its wording.
5. [Transfer design](transfer/LOCK.md), [reproduction guide](transfer/README.md) and [full decision](transfer/decision_2.json). The first 192 suites justified the final 288. The final analysis pools both batches. A [conditional challenge](transfer/CHALLENGE.md) was specified after seeing the first batch and before opening the second batch. Its script is locked against execution if the transfer gate fails.
6. The answer control passed, triggering a [separate release experiment](releases/README.md) with 47 public projects. It holds the inputs fixed under opposite rules. See the [design](releases/LOCK.md) and [decision](releases/decision.json).
7. The release interaction passed. The [terminal test](history/README.md) uses upload dates from 48 disjoint projects and substitutes either the rule or the model that selected the case. Its [locked stopping decision](history/LOCK.md) ends data collection regardless of the result.

## Demonstration with one real Python call

Use CPython 3.12 from the repository root. The following demonstration uses the standard library. The direct answer, operator choice and optional requests come from the frozen model run. Only the selected Python operation is executed. The reference is computed separately after selection if requested. Without a reveal no reference is evaluated. Indices start at zero. The CLI breaks exact ties by first position for a single reproducible demonstration. Published estimates average tied choices uniformly.

```bash
python3.12 -m delegation.demo llama s0-o1-k1 --reveal
python3.12 -m delegation.demo llama s1-o2-k2 --reveal
python3.12 -m delegation.demo q15 s0-o0-k0 --mode explicit --reveal
```

## Reproduction from archived margins

From a clean checkout, install the pinned numerical libraries. Once installed, the analysis uses no network, model or paid service. The scripts overwrite the derived tables. The verification command works separately on a clean archive.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt packaging==26.4
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m delegation.audit_runs
python -m delegation.history.invariance
python -m delegation.figure
python -m delegation.tasks
git diff --exit-code -- delegation/tasks.json
python -m delegation.screen
python -m delegation.evaluate
python -m delegation.diagnostics
python -m delegation.verify --compare
python -m delegation.tables
git diff --exit-code -- paper/tables/route_*.tex
python -m unittest discover -s tests
```

For an offline check of the entire study in a disposable directory, run `python -m delegation.replay` from the repository root with the numerical environment activated. This leaves tracked files untouched. Add `--sources` to rebuild the transfer stimuli from the two cached source archives. See the [transfer instructions](transfer/README.md) for downloads.

The figure command regenerates the appendix plot after all staged comparisons are available. The audit command sums recorded prompt and token counts across runs and checks the repeated first batches. Timing excludes model loading and overlaps between workers. The optional Git comparison checks seven CSVs at relative and absolute tolerances of 1e-8. The verifier separately enumerates tied selections, random choices and net results and checks cost totals in all 40 author-policy combinations. Compile the PDF with `tectonic paper/delegation.tex`. Initial TeX package downloads can require internet access.

## Repeat from model weights

Use a separate Linux checkout with the same Python environment, curl and a bfloat16-capable CPU. This stage downloads several GB, runs two workers of nine threads, and replaces the raw files. Check each checkpoint's license. The archived run used PyTorch 2.8 CPU on an Intel Xeon Platinum 8481C, an unpacked four-bit MLX Llama 3.2 3B Instruct and native Qwen2.5-Coder 1.5B Instruct weights cast to bfloat16. The exact revisions are fixed by the [model manifest](../crossover/models.py). Timing, small margin differences and near-ties can vary across hardware.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt transformers==4.52.4 tokenizers==0.21.4 safetensors==0.8.0
python -m crossover.models llama q15
grep -E '/(llama|q15)/' crossover/weights.sha256 | sha256sum -c -
python -m delegation.tasks
bash delegation/measure.sh
```

Then run the numerical steps starting with the thread limits. Prompt construction and candidate order are fixed in [measure.py](measure.py). Output differences use the actual unrounded logits. Exact zeros favor False or No. Exact operator ties choose the first maximal slot.

## Data map

- [Development screen](screen.csv) reports expected final accuracy for hypothetical perfect checking. The two previous studies are development data. Here margin and local uncertainty induce identical within-suite orders.
- [Inputs](tasks.json) contain all generated calls, specifications, menu permutations and the intended operator. Operator indices 0 to 3 mean less than, at most, greater than and at least. The eight statistic identifiers follow [tasks.py](tasks.py).
- Per-author CSVs give signed margins and token counts. The binding CSVs give four candidate logits and a zero-based choice. JSON metadata gives candidate token IDs, first-batch stability, elapsed seconds and prompt counts.
- [Items](items.csv) join scores, selection probabilities, executed results and reference labels. [Contracts](contracts.csv) contain paired four-call policy outcomes. [Policies](policies.csv) give accuracy, fixes, regressions, remaining errors and resource totals. Mean and intervals in this file are changes from direct answers. The request prompt is charged for all items even when it triggers no call. A binding is charged once per accessed function. Token work counts unpadded input tokens. It is not a monetary or latency measure.
- [Contrasts](contrasts.csv) compare paired policy outcomes and show minimum and maximum leave-one-statistic-out effects. [Decision](decision.csv) implements the original two-author screen. [Diagnostics](diagnostics.csv) gives slot frequencies, errors despite correct execution and hypothetical repair probabilities. Empty repair endpoints mean no probability in the interval achieves the specified one-point edge. Scores and differences are proportions. Multiply differences by 100 for percentage points.

The sample is narrow, the controller sees margin information and the statistic is prewired. The task omits arbitrary code synthesis, human time, genuine production defects and autonomous action. Direct execution everywhere is an important alternative when the complete executable rule is already available cheaply.
