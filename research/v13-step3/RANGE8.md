# Signed offset range component experiment

This standalone component proves a power-of-two signed interval for a
committed 256-element vector. It is not Step 3 or Softmax acceptance. Given a
verifier-selected minimum and width from 1 to 62, the code rejects intervals
outside the centered Goldilocks range. Committed bit planes encode each value
minus the minimum. A random multilinear evaluation checks recomposition
against the externally supplied vector commitment. For each bit plane a
randomized product reduction checks bit*(bit-1)=0; opening proofs authenticate
the claimed evaluations. Bounds and commitments are transcript-bound before
the corresponding challenges.

The test proves [-128,127] using Goldilocks and WHIR research parameters
(32 security bits and 10 proof-of-work bits). It checks altered evaluations,
another commitment, changed verifier bounds and mismatched supplied values.
The component is unaudited, supports exactly 256 elements and intervals of
power-of-two size, and has no proof serialization or size measurement. It
makes no privacy or production-security claim. It is not integrated with Port
contracts, the configured proof graph, comparisons, rescaling, EXP Lookup,
division or a Model. Arbitrary bounds, padding, constraints on intermediate
arithmetic and no-wrap need separate proved relations.

Run the component test with:

```sh
cargo test --offline --locked -p zkie-graph range8_research
```

This does not establish a complete Softmax proof or a whole-model relation.
