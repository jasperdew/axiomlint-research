# How many labels explain a self-review gain?

[English manuscript](../paper/attribution.pdf) · [LaTeX](../paper/attribution.tex) · [Main protocol](PROTOCOL.md) · [Audit extension](AUDIT_PLAN.md) · [Mapping experiment](POLARITY_PLAN.md) · [Field log](DEVIATIONS.md)

Can a verifier tell from the model's output alone whether a gain comes mainly from locating individual errors or from moving review slots between functions? The answer depends on the information available. Some comparisons have a unique explanation. Other comparisons admit opposite explanations even after checking the exact items selected by both methods and learning the entire confusion matrix.

## Evidence and limits

* **Forecasting failed its joint criterion.** The full model's Brier loss was .217 versus .210 for uniform error maps among 127 eligible Llama gains. Gemma had no gains on the generated panel. Its 1,536 True answers made both review policies identical. Qwen was secondary. Its conditional loss was .214 versus .223. The external sample contains only ten blocks.
* **A signal for correctness need not be privileged.** The Llama risk model ranked the error first on 56.4% of within-function error--correct pairs with equal function weights. Hidden-specification scoring reached 57.0% and Qwen evidence reached 60.2%. The corresponding intervals for paired differences included zero. Within one predicted class the Llama point estimate fell to 54.7%. We cannot infer introspection.
* **Exact checks can resolve the ambiguity.** Of 154 Llama gains, 125 remained ambiguous after both sets of selected calls were checked. In 39, even preserving all inspected outcomes and the total confusion matrix allowed strictly opposite explanations. Mean cost including the initial reviews was 6.05 checks out of eight. An advantage for the learned inspection order over random order was inconclusive. The certifying stop works independently of the model's estimated probabilities.
* **The Gemma follow-up failed its threshold.** On 192 fresh contracts, changing only clause order flipped 768 of 768 decisions with the inverted mapping and 352 with the ordinary mapping. The margin contrast ranked the true input higher with probability .523 [.462, .583] in 139 heterogeneous contracts. No call had four True predictions. This result is specific to these templates.
* **Two exploratory checks** in [sensitivity.csv](sensitivity.csv) were motivated by the results. Llama's loss AUROC fell from .768 to .535 on pools with different queues. For Gemma's panel-wide raw margin queue, 257 of 267 hits were expected after holding review counts per function fixed and randomly selecting within each. Global random selection gave 200.5 expected hits. These are policy diagnostics, without a new validation claim.

No software defects, developer time or actual human review quality were measured. Results concern expected Boolean values. The previous [crossover study](../crossover/README.md) uses a different attribution benchmark.

## Try the verifier offline

From the repository root, install the pinned numerical libraries as below. Each call supplies a True-minus-False margin. The first four calls form one function, the next four another. The state string is in that order. Use 1 for an independently confirmed error, 0 for an independently confirmed correct expectation and ? for unknown. CLI indices start at zero.

```bash
python -m attribution.ask --preview llama '????????' -2 -1 -4 -6 -6 -2 -2 1
python -m attribution.ask llama '????????' -2 -1 -4 -6 -6 -2 -2 1
python -m attribution.ask llama '10?????0' -2 -1 -4 -6 -6 -2 -2 1
python -m attribution.ask llama '1000???0' -2 -1 -4 -6 -6 -2 -2 1
python -m attribution.ask llama '10110000' -2 -1 -4 -6 -6 -2 -2 1
```

The example is Table 1 of the paper. Preview identifies whether the two methods can disagree, whether allocation changes and whether a gain could have multiple explanations. Forecast probabilities depend on the old training set and are unvalidated for deployment. In audit mode, the tool first requests the union of the queues, including tied calls. If the gain is positive and the evidence remains inconclusive, supply the requested independent label and repeat. The final two commands show opposite decisions. The procedure certifies only the decomposition of this observed gain. It cannot certify unchecked code or the absence of residual errors.

## Reproduce from archived measurements

Use a fresh checkout with CPython 3.12. After installation, the statistical pipeline is offline. It overwrites derived files. The archive can also be inspected directly by running only the verification and test commands after installation.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m attribution.forecast --development
python -m attribution.forecast
python -m attribution.evaluate
python -m attribution.certificate
python -m attribution.stress
python -m attribution.sensitivity
python -m attribution.polarity
python -m attribution.verify --compare
python -m attribution.tables
python -m unittest discover -s tests
git diff --exit-code -- paper/tables/att_*.tex
```

The digest is checked before label evaluation. Forecast regeneration writes a new digest, so run `python -m attribution.verify` first to inspect the untouched archive. The optional Git comparison checks 16 derived CSVs at absolute and relative tolerances of 1e-8. Byte hashes can change across numerical backends. The verifier separately reconstructs the queue weights, exhaustively checks every recorded stop against every compatible completion and validates the strict confusion-matrix witnesses. Run `tectonic paper/attribution.tex` to build the manuscript. A first build may download TeX packages.

## Reproduce from weights and upstream sources

Use a separate Linux checkout with CPython 3.12, a bfloat16-capable CPU and the activated numerical environment above. The measurement stage downloads multiple GB, uses two CPU workers with nine threads each and overwrites measured scores. Check upstream licenses. The public source archive is read as data. Each model sees only the specification and a single call, or the same call with the generic hidden instruction.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt transformers==4.52.4 tokenizers==0.21.4 safetensors==0.8.0 jsonschema==4.25.1
python -m crossover.models llama gemma q15
grep -E '/(llama|gemma|q15)/' crossover/weights.sha256 | sha256sum -c -
python -m attribution.panel
git diff --exit-code -- attribution/frame.csv attribution/index.csv attribution/coverage.json attribution/schema.sha256
bash attribution/measure.sh program
bash attribution/measure.sh schema
export MKL_NUM_THREADS=9 OMP_NUM_THREADS=9 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
python -m attribution.measure gemma normal
python -m attribution.measure gemma inverse
```

Then run the numerical steps starting with the single-thread exports. Hardware differences may affect weights near ties. The study used an Intel Xeon Platinum 8481C. We repeated the first eight inputs of every condition, 128 repeated margins with zero sign changes. The clean-checkout replay reused the CPU machine and Python environment. It regenerated the source panel and 13 main derived tables from saved margins. The polarity outputs were recomputed separately from saved scores. These checks are internal reproductions.

## Chronology and data map

* [7cc1554](https://github.com/jasperdew/axiomlint-research/commit/7cc1554) fixed the original design. The measurement scripts were committed before scoring. The archive layout correction and initial empty count remain documented. The [statistical code](https://github.com/jasperdew/axiomlint-research/commit/37ae4ed), [audit plan](https://github.com/jasperdew/axiomlint-research/commit/2f8e469) and [stricter test](https://github.com/jasperdew/axiomlint-research/commit/6aedf1c) were fixed during execution before inspecting focal results. [Planning](planning.csv) uses the already known crossover data. The original size rule remained fixed despite sparse Gemma support on development data.
* [dcadcff](https://github.com/jasperdew/axiomlint-research/commit/dcadcff) bound [input IDs](index.csv), raw measurements, [individual risks](risks.csv) and [pool forecasts](predictions.csv) using [SHA-256](predictions.sha256) before the [outcome join](https://github.com/jasperdew/axiomlint-research/commit/e737f92). The [frame](frame.csv) adds gold labels. The generator produces the labels with the data, so separation was procedural. This is an internal Git record without external registration.
* The three model names are llama (Llama 3.2 3B Instruct), gemma (Gemma 3 1B IT) and q15 (Qwen2.5-Coder 1.5B Instruct). The matching CSV and JSON files give margins, token counts, times and repeat diagnostics. The schema prefix denotes external inputs. The pinned [validation suite](https://github.com/json-schema-org/JSON-Schema-Test-Suite/tree/5010d028b8ad1ae1cce4ee85e495730cd38f374a/validation) supplied 98 schemas. Only 177 distinct hidden prompts were needed for the 392 external calls per model.
* [Pool outcomes](pools.csv) index suites by zero-based position in the combined frame, four rows each. [Summary](summary.csv) reports estimates and block intervals, [ranking](ranking.csv) the per-suite discrimination. [Quality](quality.csv) gives absolute Brier loss, AUROC, event frequencies and support. For conditional rows its mean column is comparator loss minus full loss. [Calibration](calibration.csv) uses five equal-width bins. Empty cells indicate unavailable statistics. Probabilities are fractions.
* [Checks](checks.csv) contains simulated inspection paths, [cost](cost.csv) summarizes them, [witnesses](witnesses.csv) records compatible maps and [stress](stress.csv) counts strict pairs. Format a nonnegative map identifier as eight binary digits, most significant bit first. A 1 is an error. Minus one is a missing witness.
* The [polarity design](https://github.com/jasperdew/axiomlint-research/commit/4165426) followed the original evaluation. [Normal](normal.csv) and [inverse](inverse.csv) each include satisfaction-first and satisfaction-last margins. [Items](polarity_items.csv) gives the original condition labels and [summary](polarity_summary.csv) gives equal-contract statistics. The test reuses the grammar, with new specification keys and calls. Logical equivalences are possible.
