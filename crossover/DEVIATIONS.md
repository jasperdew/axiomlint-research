# Execution notes

During collection the locked extractor returned zero Exercism examples. Inspection of the pinned archive showed that its instructions are siblings of canonical-data.json. The extractor expected an additional .docs subdirectory. This path error is corrected before scoring any Exercism example or viewing any focal model result. The first 1,040 inputs (768 controlled, 240 TheAlgorithms and 32 PyPI) are already in flight and must remain byte-identical. Parse Exercism last to preserve the original precedence of deduplication, record its data separately and score only this supplement in its own batches. Keep every other rule and the original source cap. Report it as a repaired secondary panel. The previous missing result is preserved in coverage_initial.csv.

Llama 1B had zero matched competitors in the fixed bank. Its competitor contrasts are unavailable, as anticipated at the execution lock. No widening of the distance rule.
