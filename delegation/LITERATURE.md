# Selective use of executable checks

Targeted primary-literature scan, 25 December 2026. Searched arXiv and the ACL Anthology for combinations of model confidence, uncertainty triggers, when to call tools, selective escalation, tool-use boundaries, counterfactual gain, Python interpreters, verification, tool trust and learning to defer. Checked primary abstracts and proceedings metadata. This is a focused map of overlapping claims. It is neither an exhaustive systematic review nor an independent replication. Preprints can change. Earlier work on generated test validation is covered in the [prior evidence map](../followup/LITERATURE.md).

## What has already been done?

| Source | Already established or proposed in that work | Consequence for our design |
|---|---|---|
| [Mozannar & Sontag, 2020, learning to defer](https://arxiv.org/abs/2006.01862) | Learn a rejector alongside a classifier when an expert can take over. | A benefit depends on which predictor would be right. Expert use alone is old. |
| [Gao et al., PAL](https://arxiv.org/abs/2211.10435) | A model translates natural language into programs and the runtime computes an answer. | Python as a second route is prior art. A correct runtime cannot repair a mistranslation by itself. |
| [Schick et al., Toolformer](https://arxiv.org/abs/2302.04761) | Learn which API to invoke, at what position, with what arguments and how to integrate results. | Our fixed controller cannot establish that an agent learned spontaneous tool use. |
| [Jiang et al., FLARE](https://arxiv.org/abs/2305.06983) | Low-confidence tokens can trigger active retrieval during generation. | A confidence trigger alone is not a novelty claim. |
| [Huang et al., intrinsic self-correction](https://arxiv.org/abs/2310.01798) | Revising reasoning without external feedback can hurt performance. | Count newly broken answers as well as successes. Our one-step review is much narrower than full reasoning. |
| [Ross et al., When2Call, NAACL 2025](https://aclanthology.org/2025.naacl-long.174/) | Decide whether to use a tool, clarify or decline. | We distinguish a model asking for help from a controller imposing a quota. |
| [H. Xu et al., EMNLP 2025](https://aclanthology.org/2025.emnlp-main.898/) | Estimate knowledge boundaries and align tool use with confidence. | Training a model to ask at appropriate times is established. We first require a cheap test of usefulness. |
| [Cheng et al., model-adaptive necessity, preprint](https://arxiv.org/abs/2605.14038) | Compare model-specific necessity and actual calls, and separate internal judgments from action. | Evaluate the same cases for each author and retain the unbudgeted request arm. |
| [Sun et al., When2Tool, preprint](https://arxiv.org/abs/2605.09252) | Compare prompting to internal probes for tool necessity in controlled environments. | Outputs and hidden states are different signals. Verbal requests cannot measure all decodable knowledge. |
| [Zou et al., CoBRA, Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.1325/) | Paired internal and external outcomes drive a marginal-benefit training procedure, principally with retrieval. | The closest precedent for our benefit target. We measure the value of a frozen score, without training or claiming invention of the counterfactual comparison. |
| [Bouchard, escalation in cascades, preprint](https://arxiv.org/abs/2605.06350) | Derives a decomposition of score-based escalation versus random and studies shared difficulty and cost. | Our fixed-budget subtraction is elementary. A second computation can fail precisely where the first failed. |
| [R. Xu et al., adaptive tool trust, Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.877/) | Decide when to trust tool results after generating code. | Our replacement policy always adopts the result and isolates pre-call selection. It cannot test post-call trust. |
| [Fatahi Bayat et al., ACL 2026](https://aclanthology.org/2026.acl-long.1951/) | Investigate changes in reasoning quality with code interpreters, including cases with correct execution. | We measure final Boolean correctness only. We cannot infer improved reasoning from better scores. |
| [Patil, December 2026 preprint](https://arxiv.org/abs/2612.20295) | Replay true, empty, incorrect and simulated tool outputs on arithmetic and retrieval. | Their intervention concerns following a returned result. Here the same Python backend runs with different bindings. |
| [Phalod, conditional self-verification, preprint](https://arxiv.org/abs/2605.02915) | Strong likelihood baselines and operating points can change conclusions about same-model review. | Report all resource levels and avoid attributing any gain over no intervention to targeting. |

## Additional search before the final transfer analysis

A second search for selective Python invocation, tool-integrated reasoning, overconfident code generation and query-level uncertainty found two further close preprints.

* [Kim et al., Adaptive-TIR, 11 December 2026](https://arxiv.org/abs/2612.18312) use a trained hidden-state probe and a short draft for ambiguous questions. They study Python and retrieval, with harmful turns and tool use as outcomes. This makes generic uncertainty-based Python routing particularly hard to claim as new. Their choice is between reasoning modes per query. Our constrained design fixes one call within every four-input contract and records whether the author chose the intended operation.
* [Rathnasuriya and Yang, 2026](https://arxiv.org/abs/2610.11300) study confident failures in code generation and limits of likelihood-based selection. We measure the correctness of a binary expectation after a second computation. A gain in this setting cannot be used to certify complete generated programs.

## Which outcome can we trust in software testing?

A separate search on test assertions, execution feedback and test oracle reliability gave four relevant 2026 preprints.

* [Mughal and Bilal](https://arxiv.org/abs/2607.05031) review the source of authority of a test oracle. A model's interpretation and the program running that interpretation are separate points of failure. Here the task specification supplies the authority. A correct runtime cannot establish that the binding is faithful.
* [Liang et al.](https://arxiv.org/abs/2608.19626) audit apparent gains from execution feedback when one reference program supplies the labels. We check the intended executor against separately computed answers. These still share the same formal problem definition. Neither an unambiguous human intent nor a valid requirement follows from that agreement.
* [Ma and Eisty](https://arxiv.org/abs/2607.10277) compare requirement-based and implementation-based targets for real Java bugs. Our controlled Boolean outcomes say less about generalization to real defect detection. A real repository name in a string does not turn a path exercise into a defect benchmark.
* [Kaufman et al.](https://arxiv.org/abs/2607.08885) measure how programmers assess generated assertions. We have no observations of human judgment or review time. Savings in human effort require their own evaluation.

## Narrow contribution worth testing

The broad idea that uncertainty can trigger external computation is well established. The testable question here is whether targeting still adds value after holding the number of calls per function fixed and requiring the author to select an executable comparison. We keep inputs and statistics fixed, swap the source of the comparison operator and subtract random routing under each pathway. This reaches a precise conclusion for these contracts even if tools are unreliable. It cannot show that this protocol is historically unique. A small successful pilot would justify transfer work. It could not by itself establish general model self-knowledge or a new training method.

## Author specificity and external observers

The final comparison calls for a separate search on self-prediction, peer prediction and privileged access. These papers delimit claims about the source of the signal.

* [Binder et al., Looking Inward](https://arxiv.org/abs/2410.13787) investigate learning to predict a model's own behavior relative to other models. Our authors are frozen and produce answers. We use a controller that reads the scores.
* [Ashuach et al., Masked by Consensus](https://arxiv.org/abs/2604.12373) compare own and peer hidden-state classifiers for correctness. They find domain-dependent effects on disagreement subsets. Our outcome is the signed value of an intervention, including damage, across all cases. The peer principle is established.
* [Blandfort and Pawar, Strangers to Themselves](https://arxiv.org/abs/2609.09899) show how behavioral descriptions can generalize across models. A verbal report may contain generic information about prompts.
* [Ferrara, 21 December 2026](https://arxiv.org/abs/2612.34280) studies first-person reports and external observers for stereotype bias. Our domain, timing and outcome differ. We cannot infer privileged access by showing that an output score predicts mistakes.

These additions were checked during the terminal measurement, after its protocol was fixed. The search did not identify an exact duplicate of our joint execution, rule substitution and peer substitution design. That observation does not establish historical priority.
