# Phase I Step 3: verification evidence

The restricted integer Model implements one-dimensional linear scores, masked
Softmax and Attention×V, with both one-row and two-row variants. Its static
integer specification and commitments are bound to the registered graph ID.
Verifier construction requires the approved ID from a trusted registry and
rejects a different ID; the application is responsible for that registry.
The two-row proof combines the score and mask relations and connects each
row to its own Softmax and dot reductions. It is a simplified Model rather
than a full GPT-2 attention implementation.

The final two-row test measured Commit 11.89 ms, Inference 4.12 ms, Prove
85.82 s, Verify 10.36 s, proof size 13,738,292 bytes and process peak RSS
53,616 kB. Its log SHA-256 is
340822599ddad62418d3196f390a5fa7e11e3824a2eacb58508a05980c60d28e.
Prove reused the inference context; static Commit and Inference are timed
separately. This is one test-machine run with research parameters.

The proof graph directs each operator boundary to its committed DataNode.
The verifier checks an authenticated opening for each declared operator/root
boundary. Component-level sumcheck, lookup, rounding, range and terminal
opening operations remain encapsulated in composite operators. Transcript
edges route statement and commitment binding material to each operator.
The Model verifier checks the configured integer relations; it does not
recompute the inference as a replacement for a proof.

The locked offline workspace run passed 122 tests, with one pre-existing
compiler warning in an unchanged test file. SHA-256 of its complete log:
4a0f0ef981011115407e279e1c888ea43d303c8b2f2db46fc72825052011462f.
It covers component relations, integer reference fixtures, table and tail
boundaries, rounding, range checks, graph binding, changed statements,
request-context reuse, stale-context recomputation, serialization and the
one- and two-row Model flows. The two-row test includes an explicit changed-attention statement check.
All restricted Models reject an unapproved graph ID.
A prior two-row run failed at the attention-output opening because the
256-element boundary accidentally called the 512-element linear relation.
The implementation now uses the 256-element relation. The failing and
corrected test logs are both retained on the test machine.

Real-capture evidence is recorded in MODEL.md and FORWARD_A4.md, with per-head
CSV, empty failure lists and input, capture, manifest, binary and table
hashes under results. The whole-sequence checks are forward-only. In the
capture-based proof experiment, captured X is quantized offline to form the
one-dimensional test keys with query 1; it is not a proof of native GPT-2 QK.
Same-forward FP32 P and V are quality references, and P×V is reconstructed
offline. Observed errors are not deterministic FP32 or real-function bounds.

The current precision uses a 256-entry table and yields the measured quality
tradeoff documented in FORWARD_A4.md. No application quality threshold is
provided, so this is a POC configuration and not a production recommendation.
The static port error budgets express exact integer-execution semantics; they
are not native-FP32 fidelity budgets. The current proof Model supports at
most 256 keys per row, uses one-dimensional scores and V, and employs 32-bit
research parameters. Neither protocol nor serialization has received an
independent review; no production security or privacy guarantee is claimed.
Historical native/Hint work remains available as research and is not used as
an internal execution witness in the new Model.

All Model tests and experiments must run on the designated test host with the
required coordinator authorization. Commands and input requirements appear in
MODEL.md, MULTIROW.md, ARITHMETIC.md and FORWARD_A4.md.
