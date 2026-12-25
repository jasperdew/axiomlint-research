# When a code model can rank its own errors but cannot verify them

> Across two Boolean test benchmarks, centering a small code model's scores within each function identified more mistaken expectations per review than either raw uncertainty or disagreement with a second model. The same scores often failed a simple check of logical consistency.

### Abstract

When a model supplies the expected result of a unit test, reviewers need to identify the assertions most likely to be wrong. We examine whether the model's own token scores can support that decision. Two local language models make constrained choices on 585 assertions across 141 functions from MBPP and HumanEval. We compare scores across inputs to the same function, remove the specification, reverse the requested behavior and vary the composition of the test set. A separate analysis uses archived code changes for 359 Defects4J defects across 17 projects.

For Qwen2.5-Coder-0.5B-Instruct, correct specification-based ranking within a function reached 78.9% on MBPP and 71.4% on HumanEval. With only inputs and a generic function name it still reached 66.4% and 60.0%. Scoring each contract together with its logical complement reduced average ranking accuracy to 53.9% and 51.7%. A review policy using the relative score of each assertion nevertheless recovered 65 of 149 and 43 of 106 actual prediction errors at budgets of 87 and 59 reviews. Raw uncertainty recovered 44 and 32.

These results describe a narrow use of model scores for prioritizing work. Test composition, benchmark artifacts and prompt form influence the outcome. The Java experiment found little support for transferring the earlier synthetic result about independent code completion to real patch pairs.

### Candidate contribution

Prior work documents error propagation from code into tests [1,2], label bias and batch calibration [3,4], and naturalness-based code ranking [5]. We combine three checks for Boolean test oracles. How much ranking survives removal of the contract? Does a required logical reversal change that ranking? Can a reviewer still find errors under a fixed budget? The useful distinction is between ranking an author's mistakes and independently establishing the correct result.

### Status

Exploratory working paper. The local plan records the order of experiments. Diagnostics and the budget policy were developed after inspecting earlier measurements. The two benchmark replications use new tasks relative to the motivating pilot. There is no independent preregistration or clean-room replication.

---

## 1   Protocol and estimands

### Model decisions

We ran Qwen2.5-Coder-0.5B-Instruct (Qwen) and SmolLM2-360M-Instruct (Smol) locally with PyTorch on CPU, bfloat16 hidden states, and a float32 comparison of selected output scores. Each prompt started a fresh context. We measured the difference s between the scores for the single tokens representing True and False after an assertion prefix. A positive value selects True. Magnitudes are uncalibrated. No test code or model-generated program was executed.

| Experiment | Decisions per model | Both models |
|---|---:|---:|
| Named MBPP, three prompt variants | 1,044 | 2,088 |
| Anonymous, input only and opposite instruction | 1,755 | 3,510 |
| Matched Python syntax reversal | 1,170 | 2,340 |
| Defects4J completion and two reviews | 1,077 | 2,154 |
| Two review questions on single-line edits | 512 | 1,024 |
| All new decisions | 5,558 | 11,116 |

> Table 1. Decisions are repeated measurements. The units are tasks and archived defects, with projects as an additional grouping. The earlier synthetic pilot is excluded from all totals.

### Test selection

We parsed MBPP test lists for direct equality assertions with literal Boolean answers [6]. All 116 qualifying tasks had three tests and both labels. For HumanEval [7], we extracted 237 Boolean checks across 25 functions with both labels, five to sixteen tests per function. These include literal equality, identity and negated Boolean checks. We excluded calls with variable positional arguments. The script trims common example sections from docstrings. It cannot guarantee that no example information remains.

We use the released answers as labels. HumanEval calls are extracted from test functions. MBPP's original names are kept in the order experiment. For the main controls all calls use the generic name f. Some specifications refer to an original name. Public tasks may have entered model training. No claim about unseen training data follows.

### Statistical unit

For a task, compare every positive test with every negative test. Score one when the positive test has the higher s and half for a tie. Average within each task, then equally across tasks. We use 20,000 paired task bootstrap draws for descriptive 95% intervals. For budget differences we recompute rankings in 3,000 task resamples. Intervals describe sensitivity to the observed task mix. No family-wide discovery test is claimed.

---

## 2   Scores can discriminate when answers barely change

On named MBPP, reversing the displayed order of True and False changed 222 of 348 Qwen choices and 151 of 348 Smol choices. Qwen went from 320 True choices to 98. Its accuracy moved from 198/348 to 208/348. Its within-task ranking moved much less, from 0.802 to 0.789. Omitting both answer labels yielded 0.776.

When using anonymous calls with the original specification, Qwen chose a single label for all tests on 95 of 116 MBPP functions. Even in this subset, mean within-task ranking was 0.774. This motivated examining the continuous score before making a binary decision.

![mbpp](mbpp.png)

> Figure 1. Within-function ranking accuracy. Each pair uses identical calls. The input-only condition replaces the task description with a generic statement that the function returns a Boolean. Chance ranking is 50%.

| Model and benchmark | Input only | Specification | Gain | Paired 95% interval |
|---|---:|---:|---:|---:|
| Qwen, MBPP | 66.4% | 78.9% | +12.5 pp | +4.3 to +20.7 |
| Qwen, HumanEval | 60.0% | 71.4% | +11.5 pp | +4.0 to +18.8 |
| Smol, MBPP | 52.6% | 58.6% | +6.0 pp | −2.6 to +14.2 |
| Smol, HumanEval | 56.7% | 58.3% | +1.6 pp | −7.7 to +10.7 |

> Table 2. Intervals resample functions, keeping the two conditions paired. A deterministic shorter-call heuristic achieved 48.5% on named MBPP.

### What the input-only result means

Some inputs resemble canonical positive examples. A word with a conspicuous repeated pattern might look deliberately constructed to satisfy a property. A language model can exploit that regularity without knowing which property was specified. Memorization, task composition and input morphology remain competing explanations. Because removing the specification also shortens the prompt, the gain cannot be attributed entirely to semantic reasoning.

---

## 3   A paired test of logical reversal

For every input we score a second contract that requires the opposite Boolean result. We add one sentence explicitly saying that the function returns the logical opposite. The gold label for that check is flipped. A second experiment moves the inversion into the assertion itself, holding the contract constant.

### A baseline that cancels fixed preferences

Let A be within-task ranking accuracy for the original contract and B the accuracy for its complement using the reversed labels. Let S = (A + B) / 2. An unchanged ranking contributes exactly 0.5, including ties. Any input-only rule that keeps the ordering fixed therefore has S = 0.5, regardless of how well it does on the original task. A correct ordering under both contracts contributes 1. A wrong ordering under both contributes 0.

| Model and benchmark | Original | Opposite | Paired S | Both orders right |
|---|---:|---:|---:|---:|
| Qwen, MBPP | 0.789 | 0.289 | 0.539 | 13.8% |
| Qwen, HumanEval | 0.714 | 0.320 | 0.517 | 9.6% |
| Smol, MBPP | 0.586 | 0.431 | 0.509 | 12.5% |
| Smol, HumanEval | 0.583 | 0.447 | 0.515 | 14.0% |

> Table 3. “Both orders right” requires the correct strict order for the same input pair under both specifications. S gives partial credit. These are pairwise rankings, not the percentage of tests executed successfully.

For Qwen, the paired 95% intervals for S are 0.504 to 0.575 on MBPP and 0.490 to 0.544 on HumanEval. The decline from the original ranking is 25.0 pp and 19.7 pp. The input-only baseline is exactly neutral by construction. A score near neutral may reflect failure to follow a negation instruction even when the underlying function was understood.

### Matched syntax control

To separate the wording of the added sentence from the logic of negation, we compared “assert (f(x)) ==” with “assert (not f(x)) ==” on the same calls. Parentheses are present in both prompts. The correct answer is the complement only in the second condition.

| Model and benchmark | Positive | Python not | Paired S | Both orders right |
|---|---:|---:|---:|---:|
| Qwen, MBPP | 0.754 | 0.332 | 0.543 | 18.5% |
| Qwen, HumanEval | 0.701 | 0.433 | 0.567 | 23.9% |
| Smol, MBPP | 0.616 | 0.371 | 0.494 | 19.4% |
| Smol, HumanEval | 0.576 | 0.506 | 0.541 | 22.0% |

A syntactic reversal improved the joint score on all four comparisons. Even the strongest joint result remained below one in four pairs. The two forms impose different demands. Neither can isolate an internal reasoning process.

---

## 4   Using scores to decide where to look first

Suppose an agent has already filled in multiple Boolean test expectations for a function. For each test, subtract the mean score across all tests of the same function. Multiply the result by −1 for a proposed True label and +1 for False. Review the largest values first. This ranks labels that disagree most strongly with the score pattern for that function. Computing the mean requires no gold labels or new model call if the scores were retained.

| Author and method | MBPP, 87 reviews | HumanEval, 59 reviews |
|---|---:|---:|
| Qwen mistakes available | 149 / 348 | 106 / 237 |
| Random selection | 37.3 | 26.4 |
| Disagreement with Smol | 33.8 | 23.3 |
| Low absolute margin | 44 | 32 |
| Centered scores without specification | 52 | 34 |
| Qwen centered scores | 65 | 43 |
| Smol mistakes available | 165 / 348 | 116 / 237 |
| Smol low absolute margin | 40 | 27 |
| Smol centered scores | 56 | 38 |
| Qwen centered scores on Smol labels | 72 | 43 |

> Table 4. Correctly localized wrong expectations at a review budget of floor(N/4). Fractional counts are the expectation under uniform tie breaking. These are simulated selections using observed predictions. We did not measure review time or costs.

For Qwen, precision among selected tests rose from 50.6% to 74.7% on MBPP and from 54.2% to 72.9% on HumanEval compared with low absolute margin. Paired bootstrap sensitivity intervals for the gains were +12.6 to +37.9 and +1.6 to +33.9 pp. Relative ranking left 84 MBPP mistakes and 63 HumanEval mistakes outside the budget. It cannot certify the remaining tests.

### A separate one-error experiment

For each function we flipped exactly one released expected answer, cycling through every position. We selected the single expectation least supported by its centered score. Qwen localized the changed label in 74.4% of MBPP and 27.2% of HumanEval trials, averaging equally by task. Random choice gives 33.3% and 11.6%. With inputs only, centered selection still gave 58.6% and 14.9%. This experiment has a known error count and a constructed error mechanism. It must not be pooled with Table 4.

---

## 5   Composition and transfer to real Java edits

The direct predictions and centered sign rule depend on the input batch. To measure that dependence we enumerated all three-test subsets of each HumanEval function and averaged within function and label composition. For mixed triplets Qwen's accuracy changed from 55.2% to 65.5%. On triplets sharing a single correct label it fell from 59.7% to 50.8%. Smol changed from 51.6% to 56.1% and from 54.7% to 48.8%, respectively.

The homogeneous condition matters in practice. A regression suite may contain many inputs that should all be rejected. Centering forces variation whenever scores differ. A production verifier should record the composition of the batch and avoid turning an outlying score directly into a corrected label.

### Real changes as a boundary test

From the pinned Defects4J archive [8] we took the first eligible isolated line replacement per active defect, deduplicated candidate pairs, removed long and comment lines and excluded sensitive material using a keyword filter. There were 359 defects in 17 Java projects. A subset of 128 had only the two changed patch lines. We used the archived fixed-to-buggy patch direction and up to three lines of adjacent context on each side.

For completion, compare the scores of the first divergent token after a shared prefix. For review, ask separately whether each line is correct. The model never sees the alternative during that individual review. These tasks have limited context, no issue description and no tests. The archive establishes the direction of the whole repair. One extracted line can be ambiguous in isolation.

| Measure, 359 defects | Qwen | Smol |
|---|---:|---:|
| Fixed candidate preferred in completion | 43.7% | 44.8% |
| Higher review score for fixed candidate | 54.3% | 47.1% |
| Accepted fixed and rejected buggy | 0 | 0 |
| Both candidates rejected | 359 | 359 |
| Prefer longer candidate, ties half | 64.9% | 64.9% |

The models agreed on 285 completions, 163 of them buggy. With equal project weights, continuous review ranking was 0.545 (95% interval 0.497 to 0.594) and 0.462 (0.407 to 0.517). Length is a major confound. Fixed lines were longer in 219 pairs, shorter in 112 and equal in 28. A simple length rule is an archival baseline, not a software correctness criterion.

---

## 6   Prompt sensitivity and next study

On the 128 single-line changes we placed the question last, removed the answer prefix and compared bare Yes and No tokens. We then changed only “correct” to “incorrect” and reversed the scoring direction. These variants were added after seeing the initial constant responses.

| Model and question | Accept fixed | Accept buggy | Separate correctly | Reverse |
|---|---:|---:|---:|---:|
| Qwen, correct | 43 | 42 | 8 | 7 |
| Qwen, incorrect | 128 | 127 | 1 | 0 |
| Smol, correct | 127 | 128 | 0 | 1 |
| Smol, incorrect | 6 | 6 | 0 | 0 |

> Table 5. All rows use the same 128 pairs. For “incorrect”, No means acceptance. The intervention changes the distribution of decisions without giving stable separation.

### What merits testing in AxiomLint

The earlier pilot offered two operators in a known direction. A second implementation caught all 29 Smol errors with two false alarms. Real line pairs give a different task, language and context. They reveal how little that result establishes about transfer. The most useful current experiment is a queue of suspect assertions, with a reviewer checking them against a requirement, reference implementation or executable invariant.

A prospective study should retain untouched tasks from multiple repositories and use independent auditors. Collect fresh issue text, agent-authored tests and the implementation actually produced. Compare raw uncertainty, disagreement, input-only scores, within-function centering and deterministic checks. Match review time, log false alarms, and report how many functions lack usable scores or contain just one test. Stratify by homogeneous suites in advance. Keep both new projects and model families out of method selection. Require an increase in independently confirmed defects per hour over the strongest affordable baseline before deploying.

### References and materials

> [1] [Konstantinou, Tambon and Papadakis. On the risk of coding before testing](https://arxiv.org/abs/2607.05139). [2] [Zhao, Zhou and Cohen. Evaluating and mitigating the misguidance effect of buggy code](https://arxiv.org/abs/2607.22883).

> [3] [Calibrate Before Use](https://arxiv.org/abs/2102.09690). [4] [Batch Calibration](https://arxiv.org/abs/2309.17249). [Question order and multiple choice robustness](https://arxiv.org/abs/2309.03882). [5] [Revisiting Unnaturalness for Automated Program Repair](https://arxiv.org/abs/2404.15236).

> [6] [Austin et al. MBPP](https://arxiv.org/abs/2108.07732). [7] [Chen et al. HumanEval](https://arxiv.org/abs/2107.03374). [8] [Defects4J archive](https://github.com/rjust/defects4j/tree/8c16da8230843cdc918eaf4ddb449637f02b83c6). [Qwen model](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct). [Smol model](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct).

> AI-assisted draft for human review. The archive provides scores, prompts as templates, selection scripts, model fingerprints and a dated local plan. It contains no model weights or raw repository code from the benchmark.
