# Does an input look risky under any rule?

[Internal design record](LOCK.md) · [Frozen source list](projects.txt) · [Release snapshot](versions.json) · [Stimuli](tasks.py) · [Model adapter](measure.py) · [Analysis](evaluate.py) · [Scalar replay](verify.py)

This test was initiated only after the new-domain transfer and answer-matched control passed. It asks a narrower question. Will the model check a more useful example if it gets its ranking from the rule being answered, compared with using the ranking produced for the logical complement? Ratings tied to the input alone should not change between rules.

## Scope and timeline

The [design](https://github.com/jasperdew/axiomlint-research/commit/1555787) was fixed before downloading any release lists. The [snapshot and prompt code](https://github.com/jasperdew/axiomlint-research/commit/7ffc443) preceded the measurement run. The [analysis implementation](https://github.com/jasperdew/axiomlint-research/commit/ab2a859) was committed during measurement before reading release outcomes. The two primaries are the pilot authors. Qwen 0.5B was not used for selecting the original routing method. Its transfer results were already known before this stage.

The snapshot is a filtered list of public version identifiers from the [PyPI Simple API](https://docs.pypi.org/api/index-api/), with source links and SHA256 hashes of the complete original HTTP response bodies. No distribution or project code was downloaded. Do not refresh it to reproduce the experiment. Public indexes change. The optional module delegation.releases.fetch replaces the lists with a new sample and should only be used in a separate checkout for a future study. The 48 names were selected for familiarity, not probabilistically. One project (packaging) had zero matching identifiers. No replacement was sought. The remaining 47 projects are clusters, each contributing four related pairs. Each pair uses a distinct anchor within project, but some inputs can recur. Lists in a shared ecosystem and projects with related release histories are not fully independent.

The four operators are less than, at most, greater than and at least, numbered from zero. Each project has two correct bindings at each menu position. Direct prediction sees a single rule and candidate. The binding prompt sees the same rule and four possible operations but no candidate. Calls use packaging.version.Version 26.4 and are checked with independent integer tuple comparisons. No ambiguity about prereleases or local versions is tested. The sample deliberately contains equality on every anchor. These tasks have clear authority and permit cheap complete execution, limiting generalization to real defect detection.

## Replay

From the repository root with the numerical environment from [the main instructions](../README.md), use CPython 3.12. To avoid overwriting tracked files, use the complete offline replay first.

```bash
python -m pip install packaging==26.4
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m delegation.replay
python -m delegation.releases.evaluate
python -m delegation.releases.verify
python -m unittest discover -s tests
```

For inference, first install the pinned CPU stack and verify the same three checkpoints as in [transfer](../transfer/README.md). Preserve versions.json. This loop replaces model outputs. The original run used nine CPU threads per worker. Models are deterministic, with no sampling.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=9 OMP_NUM_THREADS=9 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for model in llama q15 q05
do
  python -m delegation.releases.measure "$model" || exit 1
done
```

Then rerun evaluation and verification. Each model CSV gives signed direct scores, raw menu logits and token counts. JSON run logs give counts, elapsed wall time and first-batch stability. Items join the decisions and labels with policy inclusion probabilities. Policies report corrections, damage, accuracy, attempts and binding work. Resources reflect the original direct answers already in hand. Opposite and Shared are diagnostic contrasts using the second rule's ranking. Their extra paired context would have a cost outside this experiment. Project rows report mean outcomes, flip and translation rates and total variation (TV) between the paired selection distributions. Token counts there are mean sums per pair. Contrasts subtract each comparator from own-rule selection within the same binding channel. All differences use proportions. The intervals are conditional on these tasks and checkpoint choices. They do not measure performance on the wider population of software projects.

Swapping only the ranking keeps direct and executed answers fixed. A positive interaction can arise from rule wording, response bias or the distribution of equality cases as well as a genuinely useful confidence estimate. A null result can reflect shared priorities or similar gains under both rules. It cannot establish a mental state or an absence of information. Half the opposite-rule advantage is the shared-ranking gap by algebra. It is not independent evidence.
