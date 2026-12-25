# Transfer, self-review and verification

[Paper](../paper/verification.pdf) · [Development protocol](PROTOCOL.md) · [Frozen panel](VALIDATION.md) · [Literature](LITERATURE.md) · [Human study design](review/README.md)

[Post-paper analysis of why models differed](MECHANISM.md) separates how many slots a function receives from which examples are selected within it. This is exploratory.

## Reading the evidence

The two new authors had different outcomes on the **same 11 eligible packages**. The precommitted replication rule failed. Equal-package signed minus local precision was +15.15 pp on Llama and −9.09 pp on Gemma. Four and one packages had nonzero differences. Removing ubelt yielded +6.67 and 0 pp. The only positive Llama hit on ubelt was a documented importability example that may depend on the environment. The two authors do not provide two independent samples of projects. A zero ceiling means the queues have identical inclusion probabilities, even when both miss most errors.

The strongest no-call solution was not consistent across authors. A simple round robin had 71.2% and 70.6% macro precision vs raw uncertainty at 67.1% and 70.2%. The differences have lower bounds at or below zero. The test panel cannot be used to select and then validate this policy.

A second question asks whether *additional* checks resolve remaining errors. On the 101 unreviewed examples per model, learned escalation to 28 trusted lookups found 10 of 32 remaining Llama errors and 17 of 58 Gemma errors. Simply continuing the signed queue found 13 and 16. Raw margin found 9 and 19. Blindly replacing all remaining Llama answers by Gemma introduced 24 mistakes and removed three. Cross-model agreement is not a trusted reference.

## Controlled test and reversals

The [fixed-size protocol](TRANSFER.md) asks whether a review will leave positive expected error count when every suite has four inputs. This differs from ranking the individual errors. On 144 suites per author, minimum absolute margin achieved AUROC 0.855 versus logistic 0.793 for Llama and 0.611 versus 0.507 for Gemma. Neither paired difference excluded zero. Size alone gives 0.5. All 20,000 family resamples retained both classes. The original replication rule for the package comparison and the fixed-panel incremental-value rule both failed.

The [secondary test](PAIR_CHECK.md) uses exact opposite contracts. Llama and Gemma gave identical answers on 100/288 and 108/288 input pairs. After two individual reviews, 25/72 and 3/72 suite pairs respectively had zero expected error mass. Three conflicts guarantee a miss, but looking at which entries actually receive review improves coverage from 16 to 36 pairs and from 18 to 42 pairs. Zero false alarms are a logical consequence of the task. Reversals deliberately create another opportunity for a mistake.

For a **different** intervention, one trusted check fixes both labels of an input. Checking conflicts first increases the probability of finding at least one error by 13.7 and 10.4 points against the two-prompt margin baseline. Original-side differences were +0.3 and −3.0 points. On [previously seen package examples](BRIDGE.md), original-side differences were −8.4 and −11.4 points versus the cheaper original-only margin. All four prespecified original-side intervals include zero. Switching the package comparator to the two-prompt margin gives +7.8 and +7.7 points with intervals spanning zero. Switching the controlled comparator to original-only margin gives +8.9 and −7.9 points. The positive Llama interval narrowly excludes zero. These comparator switches are post hoc and preserved in pair_sensitivity.csv. Do not count auxiliary errors as original bugs.

## Use without labels

From repository root, pass a single package CSV with unique id, task and score (True minus False logit). Each row represents a proposed answer given by score > 0. No inference or external dependency is required.

```bash
python3 -m followup.queue_cli followup/example.csv -k 2 --method signed --audit 2 --seed 108
python3 -m followup.safety 16 5 0
python3 -m followup.alert followup/opposites.csv
```

The example is synthetic. The first command shows review, audit and unchecked sets, tie probabilities and the maximum possible signed/local precision difference. The second computes the 95% upper count of remaining errors for a **separate example** with a pool of 16, five random checks and zero observed errors. The result is six among eleven. Freeze the pool, audit size and desired tolerance in advance. Use new independent randomness, without inspecting labels or selecting a favorable seed. Adjudicate a uniform sample without replacement using a trusted reference. Do not feed selective reviews into this bound, repeat it until it passes or claim simultaneous coverage. The last command takes paired logits for the same input under exactly opposite Boolean contracts, grouped by task. It computes a sharp lower bound on expected errors across both suites after one signed review per side. In the example the first pair has at least 1.5 errors in expectation. A zero lower bound is inconclusive. The command cannot establish that the specifications are exact complements. None of the tools establishes program correctness.

## Reproduce the frozen measurements offline

Use CPython 3.12.16 and the root numerical dependencies. No downloads after installation. The checked-in files support a provider-independent replay.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests
python demo.py
python reproduce.py
python research/local_uncertainty.py --check
python -m followup.analysis dev
python -m followup.power
python -m followup.analysis validation
python -m followup.diagnostics
python -m followup.safety --study
python -m followup.robustness
python -m followup.challenge
python -m followup.review.design
python -m followup.audit
python -m followup.transfer
python -m followup.pair_check
python -m followup.precision_audit
python -m followup.mechanism
python -m followup.tables
python -m followup.verify
tectonic paper/verification.tex
```

The final command uses Tectonic 0.17.0 and requires cached TeX resources or a first online compilation. It writes paper/verification.pdf. The verifier compares tracked CSVs with HEAD (absolute and relative tolerances 1e-7). The rational test independently reconstructs all primary precision estimates. Use a disposable checkout to regenerate measurements.

## Optional new measurements

For a new pilot measurement, install the CPU stack from [METHODS](../METHODS.md) and run `bash followup/pilot_cpu.sh` from the root of a disposable Linux checkout. Compare the ten CSVs in the printed directory against followup/replayed, or copy them there in that checkout to rerun the audit. Original research/ inputs remain untouched. The completed CPU replay changed 42 of 11,116 binary decisions. All raw, local and signed hit counts in the four main pilot queues were preserved. The ten files used multiple hosts, so exact numerical identity is not assumed. The separate Metal pilot backend (python -m followup.replay in the MLX environment) writes to .venv/replay. It was stopped after Qwen and the first Smol order condition to release local resources. Its partial records are in metal_partial/, and cpu_tf.csv is the corresponding local Qwen CPU subset. The CPU subset is only the first order condition.

For the controlled and reversal experiments on a provisioned Linux CPU worker, use the same pinned CPU environment and run `bash followup/transfer.sh`. This replaces measurement files in the disposable checkout and downloads pinned source archives and weights. The primary Linux runs used PyTorch 2.8.0+cpu on an Intel Xeon Platinum 8481C, Ubuntu 24.04, Python 3.12, nine threads per author, batches of eight with right padding and no stochastic decoding. The 4-bit MLX checkpoints use affine blocks of 64. We unpack least-significant nibble first into bfloat16 using float32 arithmetic. Llama uses a tied head. Gemma supplies its own output weights. All other parameters load strictly. The CPU tokenizer checks each continuation at the actual boundary. See runs/ for IDs, repeat differences, times and counts. Concurrent jobs affected timing. CPU results can vary with thread counts, kernels and precision. Git history retains the abandoned Linux MLX invocation. No provider-specific scheduling is needed.

To reconstruct the package tasks and rescore the two new models, use the following on an appropriately provisioned Apple silicon host. This phase is resource intensive. The repository has no provider credentials and calls no billable inference API.

```bash
python -m followup.collect dev
python -m followup.collect validation
python -m followup.checks
python -m followup.download
shasum -a 256 -c followup/weights.sha256
python3.12 -m venv .venv/metal
.venv/metal/bin/python -m pip install -r followup/metal.txt
for m in llama gemma; do
  for s in dev validation; do
    .venv/metal/bin/python -m followup.score "$m" "$s"
  done
  .venv/metal/bin/python -m followup.generated "$m"
done
```

Only static AST extraction is performed on pinned project distributions. Paths, source line and zero-based example offset locate the label. Raw specifications and calls remain in the local cache. Fingerprint hashes the function name and normalized generic call. Exact matching cannot remove conceptual overlap. Digests do not confer redistribution rights. Manifests count file parse and doctest parse failures separately from Boolean examples. Input length, summary length, eligibility and filtering are executable in collect.py. Summary clarity is limited by truncation, omitted optional parameters, technical predicates, platform state and incomplete contracts. No independent clarity raters were available. Dev includes a two-row NetworkX test helper. The singletons saved in the panel are intentional.

## Data map

- **dev / validation** CSVs hold source keys and gold. Model-specific CSVs hold aligned scores and token counts. JSON contains device, observed precision, comparative token IDs, elapsed seconds, peak MLX allocation, exact zero ties and first-batch repeats. Throughput was affected by concurrent work. The exact simplified chat wrappers are in score.py. Inputs were right-padded in stable character-length order in batches of eight. Each of three variants repeats the first eight. The full-single first prompt differed from its batch by up to 0.03125 logit units across runs, with no first-prompt sign reversal. Scores are not probabilities.
- **projects / summary / strata** report package precision, equal-package bootstrap intervals and pooled selection mass. In summary, delta means signed minus local, bound is half the normalized L1 distance. The raw, local and signed formulas use no labels. The same-sign diagnostic uses subgroup means, giving zero for a one-member subgroup. Spread breaks within-suite ties by source order, then shares cross-suite cutoff ties. Other controls use extra model scores. Package sizes and error counts are in coverage.csv.
- **tasks / prediction / conditional_auc** describe first-review failure and sensitivity to uniform-error functions. The frozen neighbor feature is zero for size one and two, since it is defined only for removals leaving at least two scores. For larger sets, it equals the largest absolute change in signed score after removing one other item. neighbors.csv also records changes in top-one weight across those subsets. challenge.csv separately asks whether any error mass remains after one expected review and checks dispersion on the already observed pilot. It is exploratory.
- **routes / routing** separate perfect verification from blind replacement. In routing the last three fields are package-macro lookup precision differences vs raw with intervals. Calls and outcomes are pooled counts. The all policy costs the entire remainder. Random partial checking is equivalent in expectation to randomly checking every remaining item in a package with probability k/(n-k). The cost unit is an additional assertion check, with no claim of equal token costs or latency. checks.csv logs the partial operational reference. checker.csv reports overlap with the original queues. safety.csv enumerates all possible audit counts at fixed budgets.
- **generated** JSON preserves raw completions. CSV records four requested slots per contract. No ambiguous valid inputs under the specified integer domain. No human adjudication. The aggregate generation.csv raw field ranks low support for the written answer, uncertain ignores the answer sign. The generated-test local and signed diagnostics use their observed group means even for a single valid slot. No new generations were substituted for malformed output.
- **power** simulates an additive 0.05 effect over centered empirical noise, using whole projects or a second stage of 500 resampled suites per project. It uses a normal lower bound as a planning surrogate with 5,000 panels per size. The both column omits the replication requirement. Few development clusters, sparse budgets and discrete gains make these approximations fragile.
- **audit / audit_queues / drift** compare regenerated scores, queue hits and original per-table numerical changes. Values in the original working paper refer to the unchanged archive. Post hoc comparisons in robustness.csv include exhaustive two-sided sign flips under a symmetric paired null.

- **fixed** files record each controlled prompt input, exact predicate label, base margin and length, task events, paired outcomes and AUROCs, including by wording. The flips column of fixed_tasks is a placeholder zero because this panel uses only the base instruction. A reversal changes the target and is never treated as equivalent wording.
- **bridge** files retain the repeated base scores and Python-negated prompts keyed by example fingerprint. The CPU and Metal comparison checks identical original prompt lengths. Scores equal to zero predict False. No scores were dropped.
- **pair_checks / pair_alarms / pair_yield** contain the two distinct interventions. One row per rule and suite pair, alarm coverage, and paired bootstrap differences. The comparator field distinguishes original from two-prompt margin. The retrospective pilot uses syntax scores, resampling functions. The package analysis weights functions equally while resampling the 15 contributing packages. The controlled analysis resamples all three variants of a family together. Random seed 10881, 20,000 draws.
- **precision** files use a second forward pass with five threads and compare bfloat16 and float32 output dot products on those same new hidden states. Differences from the original include rerun effects. Seventeen original Llama and six Gemma fixed-panel scores tied. The repeat changed six and eight signs. The higher precision head eliminated ties and left the primary decision unchanged.

## Before any submission

Obtain independent replication and review, verify label authority, licensing and AI disclosure requirements, agree authorship and venue, and approve a public archival deposit before minting a DOI. The reviewer materials are synthetic and require human-subjects review and separate authorization. No participants, submission or external archive release.
