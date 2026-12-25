# Does the rule choose a better test or a different function?

Exploratory analysis of previously inspected outcomes, 25 December 2026. This is a follow-up to the ten-page paper. The primary comparisons and their status are unchanged. No new model calls or independent validation were involved.

## A switch that accounts for three quarters of the observed gap

In ubelt the budget is one review for six examples. Both models lose the slot for the function allsame and gain one for is_modname_importable. The signed rule subtracts twice the total absolute margin of opposite predictions divided by suite size from each local priority. Both models predict True twice and False once on allsame. The lone False receives a large penalty in each case.

| Model | Local choice | Correct? | Local to signed priority | Signed choice | Correct? |
|---|---|---|---|---|---|
| Llama | allsame([0, 1]) predicts False | Yes | 1.760 to −4.385 | is_modname_importable('xdoctest') predicts False | No, per example |
| Gemma | allsame([]) predicts False | No | 5.057 to −6.703 | is_modname_importable('xdoctest', sys_path=[]) predicts False | Yes |

The documented answer for the empty iterable is True. Importability depends on the environment. The Llama hit is fragile. Moving from +100 to −100 points on this one package contributes 200/11 = 18.18 points to a 24.24 point difference in equal-package effects. That is 75% of the original gap. Removing the package and renormalizing yields +6.67 and 0.00 points. A zero mean need not imply identical choices.

## A diagnostic intervention on review allocation

Keep the predictions, labels and package budgets fixed. Let Q(A,R) be precision when policy A assigns the number of slots per function and R fills those slots within each function. L denotes local uncertainty, S signed centering. The two observed policies are Q(L,L) and Q(S,S). Compute the other two by exchanging one component at a time. Uniform ties at the global cutoff induce a hypergeometric distribution over each function's number of slots. Average reranked hits over this distribution. Both no-change paths reproduce the original policies in expectation.

Define the allocation contribution as the average of Q(S,L) − Q(L,L) and Q(S,S) − Q(L,S). Define the within-function contribution as the average of Q(L,S) − Q(L,L) and Q(S,S) − Q(S,L). They sum to the observed difference. This symmetric two-factor attribution shares interactions equally. It is an accounting convention, not a causal model of the network.

| Panel | Model | Total gain, pp | Allocation, pp | Within functions, pp |
|---|---|---:|---:|---:|
| Development, 5 packages | Llama | +5.99 | +5.99 | 0.00 |
| Development, 5 packages | Gemma | −5.15 | −5.45 | +0.30 |
| Validation, 11 packages | Llama | +15.15 | +15.15 | 0.00 |
| Validation, 11 packages | Gemma | −9.09 | −7.95 | −1.14 |
| Controlled, 144 single-function suites | Llama | +1.16 | 0.00 | +1.16 |
| Controlled, 144 single-function suites | Gemma | +3.47 | 0.00 | +3.47 |

The allocation difference is 23.11 of 24.24 points, or 95.3% under symmetric attribution. With allocation changed first the figure is 100%, with allocation last 90.6%. These are descriptive decompositions of the same observations. The 75% and 95.3% overlap. They must not be added. In the controlled panel the budget is exactly one per suite, so allocation cannot contribute. Other differences in domain, backend and task mix prevent interpreting that panel contrast as causal.

**Two checks.** If the within-function review order is uniform under both allocation policies, the validation gains become +8.56 and −7.01 points. If each model's two queues are evaluated against the other model's errors instead, gains become −3.79 and −2.27 points. This changes the evaluation target. It does not simulate adopting a peer answer. The evidence supports an allocation explanation for these measurements, without distinguishing model size, training, prompt sensitivity or general reasoning ability.

Run `python -m followup.mechanism` from the repository root with the numerical requirements installed. See [per-unit contributions](mechanism.csv) and [all 258 validation decisions](switches.csv). Values use proportions. The moved column is total variation of normalized selection weights. The test suite checks against enumeration of tied cutoffs and the archived development and validation tables.

## Next experiment to freeze before new data

The strongest falsifiable question is whether changing unrelated competing functions reverses the apparent advantage of self-review on the very same model outputs. Compare multiple sizes within each of at least two model families. Use new deterministic functions with independently executable specifications. Exclude environment-dependent outcomes. Design separate development and validation repositories, and determine sample size using repository-level effects before opening validation labels.

For each model, score each input once. Freeze all candidate rows, true labels, target scores and budgets. In balanced crossover blocks, regroup identical functions into equal-sized review pools using randomized permutations. Assign each focal function to competing functions with unanimous predictions or mixed predictions, matching suite lengths and absolute margins. Record infeasible matches. Use each competitor equally often. Include a random grouping control. No competing example enters the model prompt. This intervention isolates the scheduling effect of competition, not an effect of prompt context on model reasoning.

The primary outcome is the change in the probability that a fixed, erroneous focal assertion receives review under signed versus local ranking across assigned pools. The control is the same comparison with slots fixed per function, where competing pools must have no effect. Report overall precision, missed original errors and the two hybrid policies as secondary endpoints. Average over unique focal tasks and resample whole independent repository blocks, retaining all permutations of each block together. Permutations do not increase the number of independent tasks.

A persistent model-family difference under fixed quotas on matched tasks would challenge the allocation account. If differences instead follow the competing test pool within each model, prioritize learning when a function merits review. A separate preregistration must specify model revisions, exact matching, minimum effect, sample size, uncertainty, exclusions and held-out decision rules. This note does not freeze a new validation study.
