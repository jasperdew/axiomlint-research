The [transfer study methods and data dictionary](followup/README.md) cover A1–A6, the frozen package panel, generated tests and independent audit calculations. The historical instructions below concern the pilot.

# Boolean test expectations and patch choices

- Files beginning model_ and smol_ record Qwen2.5-Coder-0.5B-Instruct and SmolLM2-360M-Instruct respectively. These ten files are the inputs for the offline analysis. They contain task or bug IDs, expected Boolean values where relevant, and score differences. They do not contain benchmark source text.
- mbpp gives the True minus False token score in the TF, FT and neutral conditions. controls records the same score after renaming calls, removing the specification or requesting the complement. syntax places negation in Python. In these two reversal conditions the gold field always refers to the original outcome. Reverse it for a negated test.
- patch contains the difference in the scores of the fixed and buggy first divergent tokens, then the Yes minus No scores for each candidate shown separately. polar gives the alternate prompt scores on the one-replacement subset. All paths refer to public benchmark IDs. The one-based or zero-based nature of an AST traversal index does not affect the model. The program stores zero-based indices.
- stats.py reproduces the order experiment. paired.py covers the anonymization and input-only check. symmetry.py and syntax_results.py compare opposite instructions. triage.py and sensitivity.py measure the review queue and composition effects. review.py and polar_results.py evaluate actual archived contrasts. The terms model and smol in results refer to the same two checkpoints throughout.
- No unrestricted generations or repository builds took place. Each prediction scores a constrained alternative at a single position. The functions that parse benchmark expressions use static syntax trees. The first-token preference test does not estimate full program likelihood.

### Optional regeneration of model scores

Use a separate environment with the numerical requirements above plus CPU PyTorch 2.8.0, transformers 4.52.4, tokenizers 0.21.4 and safetensors 0.8.0. Use the model directories model and smol at repository root. Download only the files enumerated in research/models.sha256 from [Qwen](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct/tree/main) and [Smol](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/tree/main). Verify the file digests. Model and benchmark licenses remain with their original providers. This phase can download benchmark files and writes new measurement CSVs. Hardware-specific math kernels can change near-ties. Starting with an empty benchmark cache is supported.

```bash
set -e
sha256sum --check research/models.sha256
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
for m in model smol
do
  python3 research/mbpp.py "$m" "$m"
  python3 research/controls.py "$m" "$m"
  python3 research/syntax.py "$m" "$m"
  python3 research/patches.py "$m" "$m" defects4j.zip
  python3 research/polarity.py "$m" "$m" defects4j.zip
done
python3 reproduce.py
```

Data sources are [MBPP](https://github.com/google-research/google-research/tree/master/mbpp), [HumanEval](https://github.com/openai/human-eval) and [Defects4J at the exact commit](https://github.com/rjust/defects4j/tree/8c16da8230843cdc918eaf4ddb449637f02b83c6). The scripts check SHA-256 for the first two files and the Git revision stored in the Defects4J ZIP comment. In case upstream data change, recover the matching historical copy before rerunning. The case filter, naming logic, templates and exclusions are executable in the scripts.
