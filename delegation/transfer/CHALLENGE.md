# Conditional falsification after transfer

25 December 2026. Recorded after the first 192 transfer suites and while the second batch runs, before reading any second-batch scores or outcomes. This plan cannot change the transfer decision or provide a way to rescue it. Only run it if the full original transfer gate passes. No new model work for this step.

## A trivial explanation

A useful uncertainty rank might just pick the less common Boolean answer. A narrow question for a paper about self-monitoring is whether the *magnitude* of the output gap helps once we hold the selected answer fixed. Define three controls on the 288 untouched second-batch suites, reported separately from the interim batch. Each spends exactly one execution and uses the same cached operation as the target.

1. Condition on the Boolean picked by the minimum-margin policy and select uniformly among calls with that answer in the same suite. Average over tied minima. This diagnostic can use the router's selected answer. It deliberately preserves all gains from choosing one sign over the other. The gap versus this control is the within-answer component. The remaining gain versus uniform is the between-answer component. When all answers match, the second component is zero. When the selected answer is unique, the first is zero.
2. Select uniformly among calls having the less frequent answer. If all answers match or the split is even, select uniformly among all four.
3. Learn which answer group to pick using only first-batch net changes by domain, number of True predictions (0 to 4), and Boolean prediction. Shrink the estimated gain toward the domain mean with eight pseudo-observations. Within a suite, pick randomly among calls having the highest prediction. Never use second-batch data for fitting.

## Decision

Use the original author-bound outcome. Bootstrap whole suites within panel with deterministic seed 61102 and 20,000 draws. Both primaries must beat all three controls by at least one percentage point and have positive paired lower 95% bounds against each. Also require positive within-answer direction on the small checkpoint. The two magnitude components must reconstruct the uniform contrast. Report all domains and concentration of unique picks. Retain all original prompt-sensitivity results.

This test is conditional on a successful pooled study including these same suites. The split protects the comparator from fitting to test labels but cannot supply independent confirmation. Intervals are descriptive. If this challenge fails, keep the original transfer result and stop pursuing a general self-monitoring claim. Further work on magnitude would need a fundamentally new reason, beyond another rerun. If it passes, seek a genuinely new source, family or task and register its design before accessing outcomes. The goal is to see if the magnitude has a material, portable effect after inexpensive answer-based controls.
