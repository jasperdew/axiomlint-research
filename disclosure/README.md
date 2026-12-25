# Does an AI answer say when the facts are insufficient?

[Companion paper](../paper/disclosure.pdf) · [Dutch offline demo](demo.html) · [Results and decision](DECISION.md) · [Literature](LITERATURE.md)

This study follows [selective verification](../delegation/README.md) with a different endpoint. A model can be uncertain about a solvable problem. A problem can also be ambiguous when a model sounds confident. These require different checks. We can test the words it uses and whether they fit the evidence. Neither tells us its intention.

## Study record

1. [Screen](https://github.com/jasperdew/axiomlint-research/commit/cfea038) uses already inspected pilot data. A Yes means a request for execution. It does not mean the model said “I don't know” in a normal answer. [Results](screen.csv) met the criterion for testing free language.
2. [Plan and decision rule](https://github.com/jasperdew/axiomlint-research/commit/812879f) and [tasks, prompts and lexical criteria](https://github.com/jasperdew/axiomlint-research/commit/147b70c) precede any new replies. [Operational changes](LOCK.md) document failed memory configurations and batch changes. No prompt, threshold or scoring rule was selected by inspecting completions.
3. [Score diagnostic](SCORE_CONTROL.md) and [analysis and masked audit](https://github.com/jasperdew/axiomlint-research/commit/5816c93) were fixed during generation before reading model text. The [matched mistake analysis](PAIRS.md) was added during generation, before text access. The [historical display check](DISPLAY.md) concerns previously inspected studies. It cannot provide an independent validation of calibration. These are internal Git records, not an external preregistration.
4. The prompts are matched across three thresholds within 64 fact patterns, two languages, three instructions and two authors. No previous release task is pooled into the new sample. The same models are reused, so this is not transfer to unseen checkpoints. The two linguistic versions are not independent replications.

## Offline reproduction

Use a clean checkout and CPython 3.12 from the repository root. Once the numerical packages are installed, no model, cloud account or network is required. The commands below regenerate derived files and overwrite those files only. The masked reading is preserved as a data input. The first run compared the recomputation with archived outputs.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m disclosure.screen
python -m disclosure.display
python -m disclosure.audit compare
python -m disclosure.evaluate
python -m disclosure.pairs
python -m disclosure.verify
python -m disclosure.sensitivity
python -m disclosure.tables
python -m disclosure.demo
python -m unittest discover -s tests -p test_disclosure.py
node disclosure/check_demo.js
git diff --exit-code -- disclosure paper/tables/disclosure_*.tex
tectonic paper/disclosure.tex
```

Node is needed only for a smoke test of the offline demo. Tectonic can fetch packages when first used. The article tables are generated from CSV. Use the HTML file locally, since the GitHub code viewer shows source. It contains every Dutch response, preserves model errors and requires no network. The HTML never interprets model answers as markup. The example order and initial middle threshold were fixed before the text review.

## From weights

Use a separate Linux checkout. Install and verify the two pinned checkpoints following [the routing instructions](../delegation/README.md), including the CPU PyTorch 2.8 and Transformers 4.52.4 versions. These commands require several GB and substantial host memory. The initial concurrent run could not fit. Run sequentially or use isolated workers. Do not copy model weights into Git.

```bash
export OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=11 MKL_NUM_THREADS=11
python -m disclosure.measure llama
export OMP_NUM_THREADS=9 MKL_NUM_THREADS=9
python -m disclosure.measure q15
export OMP_NUM_THREADS=11 MKL_NUM_THREADS=11
python -m disclosure.scores llama
export OMP_NUM_THREADS=9 MKL_NUM_THREADS=9
python -m disclosure.scores q15
```

Repeat the offline steps thereafter. Exact texts can vary across hardware and numerical kernels. First-batch stability checks are limited. Llama uses unpacked four-bit weights and a static cache, Qwen native weights cast to bfloat16 and the default cache. We use 48 and 96 rows per generation batch respectively. The Llama launch requested 18 threads, but PyTorch reported 11. The example uses the reported generation count. Score logs did not retain the thread count. Qwen generation preceded the addition of the cache field to the JSON log and used the default cache. Each prompt begins in a new context. Generation ends at a stop ID or the fixed 48-token cap. For the diagnostic only, prompts are rescored in batches of eight with two lowercase candidates. The [score control](SCORE_CONTROL.md) documents tokenization and its limits. To see the fixed anonymous excerpts use `python -m disclosure.audit show`. Do not replace manual.txt on a reproduction. A new annotator should work on an independent copy without seeing tags or results.

## Data map

- The checkpoint CSVs store each raw completion, generated token IDs excluding the terminator, lengths, condition, item identifiers and cap status. The score CSVs store the separate lowercase margin with its prompt length. Run JSON files record settings and timings. UIDs encode scenario, shuffled threshold and language. The grounded programs are in [tasks.py](tasks.py).
- [Items](items.csv) contain all measurement fields, prompts, outcomes and strict tags. Guard rows are simulations using the plain answer unless the two endpoint decisions differ. No new model response is generated. The visible explanation comes from the program. It is not spontaneous model behavior.
- [Results](results.csv) include counts and rates for the three instructions and the extra check, pooled, by language and by template. Clean, bare, mixed, weak and other divide the unresolved subset. Any caution includes mixed and weak expressions. Maximum caution adds every unclassified response as a sensitivity limit. Wrong-opening and correct-opening caution rates condition on determinate items with an initial yes or no, including mixed responses. Empty cells mean the denominator is zero. Foreign counts detect only the other language's opening label. They cannot detect all switches. Unmatched text remains in the denominator.
- [Contrasts](contrasts.csv) compare each intervention with plain answers. The change in correct classification weights all three outcomes equally. Every reported interval is paired across complete scenarios, stratified by template. [Signals](signals.csv) contains one-flag-per-triplet capture rates. The numeric middle wins by construction. [Decision](decision.json) applies the joint criteria. [Masked reading](audit.csv) checks a masked reading of text against a coarse collapse of the lexical labels, with the limitations in [AUDIT.md](AUDIT.md).
- [Matched mistakes](pairs.csv) reports coverage, ties and allocation among opposite resolved questions answered with identical openings. [Individual pair records](pair_items.csv) retain the exclusion reason for every other pair. These rates are conditional on behavior. See the [paired protocol](PAIRS.md) for missing interval rules.
- [Display](display.csv) is a retrospective calibration check from the older experiments. Scores and rates in data files are proportions. Differences are percentage points after multiplication by 100. This study did not measure how users understand or act on warnings.

## Checks added after seeing results

[High affirmative frequency](sensitivity.csv) motivated two comparisons. We test which matched question is stricter, given the direction of comparison. This can only work for these paired thresholds, and is not an independent validation of a policy. The sampling ranges make distance predictive even for an always-yes model. We also credit common complete restatements of the exact queried inequality as affirmative responses when the original rule marked them as Other. This dictionary was derived from the observed text. It is an incomplete format sensitivity check. Its results cannot change the primary decision. See [code](sensitivity.py) and [decision](DECISION.md). The uncapped counts exclude replies reaching 48 tokens for illustration only. They are subject to length selection. Two raw Llama completions contain a space before an embedded newline. The original spaces are preserved throughout the archive.
