# Decisions on targeted execution

The question is how much choosing the check contributes after separating out the general utility of execution. A second computation gets the original inputs and a natural-language rule. The same checkpoint independently translates the rule into one of four prewritten operations. The tool can therefore fail even when Python itself is perfectly reliable. All corrections and regressions count. All claims below are conditional on the supplied task families and model checkpoints.

## Evidence leading to the new-source test

| Stage | Result and reason to proceed |
|---|---|
| [Prior-data feasibility](screen.csv) | Two of three checkpoints passed with ideal checking. Gemma 1B had less than a point of advantage and lost to longest. It did not qualify. |
| [Sequence pilot](decision.csv) | With model-selected comparisons, Llama 3B and Qwen Coder 1.5B gained 1.76 and 2.00 points over uniform. This was enough for the planned replication. Neither pilot interval established superiority over longest. |
| [Only futility look](transfer/contrasts_1.csv) | At 192 suites the primary gains were 1.99 and 2.31 points. No early success was possible. We measured the remaining 288 suites without further looks. |
| [Full transfer](transfer/contrasts_2.csv) | Both primary checkpoints cleared every condition. Their 1.73 and 2.38 point gains against uniform remained positive against all five fixed controls. The smaller model met only a direction requirement. Its interval against uniform included zero. |
| [Answer-matched control](transfer/challenge.csv) | On the 288 later suites, preserving the selected Boolean and randomizing within that answer group cost 1.13 and 2.45 points for the primaries. Both also beat rare-answer and fitted sign-only policies. This was conditional on the pooled pass. It justified a fresh rule-specific test. |

## How substantial is it?

With 480 executions per 1,920 answers, the targeted policy repaired 194 Llama answers and broke 21, giving 173 net corrections. Random checking gave 139.75 net corrections in expectation. For Qwen 1.5B the counts were 202 repaired, 33 broken and 169 net, versus 123.25 net with random selection. The differences represent about 7 and 10 extra correct answers per 100 checks. The larger share of the improvement comes from executing a check at all. The small Qwen's targeted policy broke 84 correct answers and the gain against uniform nearly vanished in the second batch.

Changing the order of True and False changed the selected case in around 61% of sampled Llama suites and 24% for Qwen 1.5B. A favorable average does not identify a safe individual case. Both Qwen checkpoints lost to random on the Unicode subset. Explicit requests in the pilot were weaker than the margin. Qwen 1.5B requested execution on every pilot case. These are separate signals.

## The strongest positive result

On [published versions from 47 projects](releases/README.md), each input appeared under complementary rules. On the very same direct and tool answers, ranking with the current rule instead of its opposite added 9.24 points for Llama, 2.73 for Qwen 1.5B and 2.19 for Qwen 0.5B. The paired intervals against the opposite rule were [7.51, 10.90], [0.93, 4.39] and [0.66, 3.66]. Even sharing a symmetric mixture of the two rankings lost over one point in both primaries. These gains are against a deliberately mismatched diagnostic. Against random the gains were 5.27, 4.45 and 2.26 points respectively. Only the latter comparison represents the advantage over an uninformed queue.

This ruled out a purely input-fixed ranking as a complete explanation on this sample. The authors did not reliably invert their answers when truth inverted. Project metadata is real, while the rules are experimental and include equality. This justified one final comparison under explicit negation and no equality examples.

## Final decision

On [48 previously unused upload histories](history/README.md) with no equality cases, targeting beat random by 4.72 and 3.39 points for Llama and Qwen 1.5B. Selecting under the correct rule instead of its opposite added 5.47 and 6.90 points. Both cleared the prespecified rule-sensitivity test again.

For Llama's answers, using its own ranking instead of Qwen's improved accuracy by 4.04 points [2.47, 5.60]. For Qwen's answers, its own ranking scored 0.65 points below Llama's [−2.73, 1.43] on the signed own-minus-peer scale. The mean paired interaction was +1.69 [0.46, 2.93]. The per-author requirement failed. A positive joint mean is insufficient to say that each author best recognizes its own errors. There is also no evidence of equivalence or of a reliable peer advantage for Qwen.

A structural audit after scoring explains an important limitation. With equality excluded, a wrong direction reverses all four calls. The resulting penalty is constant for all one-check policies within that suite. All equal-quota accuracy differences therefore coincide exactly with the ideal-binding contrasts. This is a useful diagnostic of direct errors, and a weak test of robustness to selective tool failures. The version panel did include equality, where this cancellation is not automatic. See [the audit](history/invariance.py) and Section 10 of the report.

**Stop collecting data.** The evidence warrants a bounded empirical paper on the value of prioritizing checks and how to identify what the priority depends on. It does not warrant a general claim about introspection, autonomous requests or a universal deployment rule. Keep the failed author criterion. A future study of free-form agents or actual defects would need a distinct question and evidence. No external submission has been made.

## Deployment and reproducibility

Use a fully specified, validated executable rule wherever it can be run inexpensively. When only a subset can be checked, record initial answers and score margins, and compare the selected cases with an equally sized random sample on the intended workload. Count correct answers lost. Check whether operation selection is trustworthy before applying every tool response. With the author translating the date rule, checking everything repaired 113 Llama answers and broke 98, compared with 57 repairs and 17 losses under targeting. The observed difference favoring targeting was imprecise [−0.39, 7.03] points. Qwen benefited markedly from checking all cases.

In a clean checkout the offline replay with both cached transfer sources matched 49 regenerated files. This is computational reproducibility conditional on saved scores. The project did not obtain independent author replication. The 13 run records count 12,832 original predictions, 3,208 binding prompts, and 20,968 total prompts including secondary measurements. Repeating the first batch of each condition gave zero winner changes, with a maximum absolute logit difference of approximately 0.101. The literature map is a targeted comparison and cannot establish historical priority. This report is a research draft.
