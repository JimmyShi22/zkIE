# Full GPT-2 numeric range census

Research-only full-model orchestration. Production `Gpt2Block` remains a single
Block with unchanged proof/configuration code; no full-model proof is generated.
The shared independent Scheme A LayerNorm is extracted from the existing
`step4216-single-block/reference.py` into its `kernels.py`. The new driver reuses
those reference kernels and the already frozen EXP/GELU tables, and extends only
weight selection, twelve-layer orchestration and observation. It does not add
production operator or Model implementations.

`census.py` records exact integers, ranges and eager native FP32 comparisons.
`capacity.py` computes separate conditional static arithmetic intervals.
`embedding_compare.py` isolates old quantize-after-add versus shared Q12 WTE/WPE.
`summarize.py` publishes aggregate CSV/JSON only; raw tokens, weights and hidden
states remain in the internal evidence archive. `test_numeric.py` checks exact
wide arithmetic, original LN semantics, signed rounding and active-domain rules.

No sample extremum is a certified contract. A wider Python integer result is
not evidence that the production Goldilocks path accepts that result. See the
final report for actual coverage, limitations and recommendations.
