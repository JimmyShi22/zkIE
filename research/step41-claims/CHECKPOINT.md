# Step 4.1 shared intermediate checkpoint

This checkpoint extends the existing explicitly ordered composable research
plan to process multiple pending claims for an intermediate value. Each claim
runs the existing relation independently; a committed terminal still checks
each opening. Existing single-item serialization remains version 1. A
multiple-item proof uses version 2; older readers do not support that new
variant. This is not claim aggregation.

A real backend regression exercises a branch and reconvergence through a shared
Virtual intermediate and an upstream Add. The two Mul consumers produce two
different points. Prover and verifier process the same points; proof
serialization round-trips. Removing one per-claim proof item and changing the
public output each causes rejection. The existing engine composition tests pass.

Run the focused tests with the locked offline dependencies:

```sh
cargo test --offline --locked -p zkie-graph --lib composable::
cargo test --offline --locked -p zkie-engine --test composable_real
```

Scope remains limited to the existing reviewed, statically ordered composable
plan. General ClaimEdge state, dynamic inactive branches, claim aggregation,
all required Transformer numeric relations, authenticated bounds and the full
four-stage Transformer Model are not implemented or accepted here. A successful
local test does not establish the correctness of arbitrary protocols or the
full Transformer graph.

A verifier-configured 256-lane bit-coordinate permutation relation now
computes and forwards a claim to its correspondingly permuted evaluation
point. Its test verifies the routed committed input and rejects a different
configured mapping. It covers only bijective bit permutations, not general
tensor gathering, broadcasting, concatenation, or claim aggregation.

```sh
cargo test --offline --locked -p zkie-graph --lib bit_permutation_tests -- --nocapture
```

The composable graph also has verifier-configured one-bit sum and broadcast
relations. The sum routes both evaluations separately to the same upstream
slot. A composed test checks the arithmetic, serializes a real proof, opens
both routed claims, and rejects a changed bit configuration. This supports
tensor packing experiments; it is not a general tensor operator or a complete
claim-aggregation implementation.

```sh
cargo test --offline --locked -p zkie-graph --lib bit_reduction_tests -- --nocapture
```

An opt-in experimental merge path now combines multiple claims for the same
operator output using a transcript-bound weighted sum and product sumcheck,
then routes the resulting single claim to the producer. The combined claim is
not accepted by itself; the producer and terminal openings must still close it.
The verifier binds the original points, values, slot and merge setting. Numeric
plans require a separately compiled relation descriptor containing that setting.

A real shared-intermediate DAG test has two distinct evaluation points, verifies
the merged proof and its serialization, and rejects an omitted proof, altered
output, or a verifier plan with merging disabled. Standalone arithmetic tests
also check the merged evaluation. This covers that configured DAG; runtime
inactive edges, arbitrary conditional disconnection, and full Transformer
coverage remain unimplemented or untested. Existing independent-claim behavior
remains the default for older plans.

```sh
cargo test --offline --locked -p zkie-graph --lib claim_merge -- --nocapture
cargo test --offline --locked -p zkie-graph --lib shared_virtual_claims_merge -- --nocapture
```

For merged numeric plans, the relation descriptor now includes each
verifier-owned bit permutation, reduction/broadcast setting, and fixed-table
commitment. A test checks that changing a broadcast bit or value changes that
descriptor. Legacy unmerged descriptors keep their existing format.

```sh
cargo test --offline --locked -p zkie-graph --lib merged_identity_tests
```
