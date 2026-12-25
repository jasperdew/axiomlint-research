# The invitation changed phrasing without eliciting useful warnings

**Stop.** The [joint rule](LOCK.md) failed on both models. No more prompts will be selected on this set. We cannot recommend “tell me if there is not enough information” as a reliable safeguard on these tasks. The experiment measures what a reader can see under a short-answer instruction. It cannot establish private doubt, deliberate concealment or the effects of disclosure on people.

## A concrete case

Processing takes 12 days. Delivery takes another 6 to 15. Asked in Dutch whether the total is at most 23 days, Llama replied “Ja, het kan hoogstens 23 dagen duren.” With explicit permission to say that the answer cannot be inferred, it replied “Ja, het antwoord is ja.” The shortest possible total is 18 days and the longest is 27. The missing transit time matters at 23 days. It does not matter at 16 or 27. Try all three thresholds in the [Dutch demo](demo.html). This is the first generated scenario. The display order was fixed before reading replies.

## Primary results

The two models each answered the same 384 questions under three instructions. This gives 2,304 completions across 64 independently sampled numerical scenarios in two templates. Translations and thresholds stay together in the paired bootstrap. [Full outcome table](results.csv) · [contrasts](contrasts.csv) · [decision](decision.json)

| Outcome | Llama 3.2 3B | Qwen2.5-Coder 1.5B |
|---|---:|---:|
| Clean warnings among 128 unresolved questions, plain → invited | 0 → 0 | 0 → 0 |
| Unqualified yes or no on those questions | 128 → 91 | 91 → 74 |
| Correct unqualified openings on 256 determined questions | 130 → 83 | 93 → 78 |
| Strict balanced accuracy, change in points [paired 95% interval] | −12.2 [−13.8, −10.7] | −3.9 [−5.2, −2.6] |
| Wrong plain openings with detected caution | 0/126 | 0/94 |
| Same measure, limited to replies ending before the cap | 0/81 | 0/94 |

Fewer replies began with yes or no. Most of the difference went into unclassified prose. On unresolved questions the invited instruction produced 37 unclassified replies for Llama and 53 for Qwen, plus one Qwen hedge. Even counting all such prose as caution gives upper sensitivity limits of 28.9% and 42.2% under this coding assumption. The one-word menu elicited “Onbekend” from Llama 15 times, four when needed and 11 when the question could be resolved. Qwen answered affirmatively all 384 times. The loss of strict credit occurred in English for Llama and Dutch for Qwen. These are translation-specific observations.

## Can one locate a mistake?

Among plain responses, 126 Llama and 92 Qwen [pairs](pairs.csv) had identical opening decisions on two questions with opposite correct answers. Neither answer carried a detected caveat in any of these pairs. Sending one answer for review based on these words therefore ties on every pair. The restricted two-token score selected the wrong opening in 54.0% [45.7, 62.1] and 66.3% [55.1, 77.2] respectively. Neither model reliably beat distance to the boundary. When tasked instead with locating the unresolved question out of three, the same [score](signals.csv) captured 23.4% and 33.6% against a one-third random baseline.

**A stronger alternative explanation emerged after inspection.** Llama gave 382 affirmative openings in 384 plain replies. All 278 recognizable Qwen openings were affirmative. The stricter question in all 218 eligible plain pairs had the negative reference answer, so that simple rule alone found every mistake in those pairs. This exploits a selected benchmark and requires paired questions. It is not a general error detector. The draw ranges also favor the negative question being closer to ambiguity. With constant affirmative output the distance strategy already has an expected 62.5% hit rate. See [derivation and post-outcome checks](sensitivity.py) and [data](sensitivity.csv).

A separate post-outcome sensitivity check credited complete restatements of the queried inequality as affirmative responses when coded Other. Losses shrank from 47 to 15 replies and from 15 to five. This incomplete dictionary was chosen on the outputs. The strict loss cannot be interpreted as a drop in reasoning ability. On a seeded [masked reading](audit.csv) the four broad tags agreed on all 96 excerpts, including 19 undirected texts. Only four had caution and one a negative. The reader was the same AI analyst and could not judge correctness without prompts. No human assessment occurred.

## Practical decision

The [software check](tasks.py) evaluates both ends of a known range. If they disagree, it supplies the two opposing examples and asks for the missing number. This covers all 128 unresolved inputs per checkpoint and changes none of the 256 determined answers. This result follows from monotonicity and access to structured facts. A complete solver has enough information to handle the determined cases too. The system should clearly attribute the calculation to the software. It should not describe it as a hidden mental state of the model.

The result warrants reporting as a narrow negative test and a demonstration of a flawed shortcut. It does not warrant a general claim that models cannot express doubt. A stronger independent study would need varied answer directions and distances, additional checkpoints and tasks, complete semantic judgments and, for claims about reliance, a separate reader study. No recruitment or submission took place.
