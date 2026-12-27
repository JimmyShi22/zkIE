# Step 4.1 bounded variable-denominator RNE component

This is a component checkpoint, not a Transformer Model proof. It composes the
existing committed range, linear and multiplication components for 256 signed
numerators and positive per-lane denominators. The inputs, outputs and
auxiliary columns are separately committed; a future graph must bind their
roots to the corresponding model data.

For each lane the integer statement is:
```text
n = d*q + r,       q = 2*h + p,       p in {0,1}
d + 2*r >= 0,      d - 2*r >= 0
p*(d + 2*r - 1) >= 0,  p*(d - 2*r - 1) >= 0
```
The last two conditions select an even q on a half-integer tie. All variables,
products and inequalities are checked using the stated signed ranges in the
component; no verifier recomputation of the full input is used.

Supported inputs satisfy -2^35 <= n < 2^35, 1 <= d <= 2^20 and
-2^15 <= q < 2^15; lanes outside this domain are rejected during computation.
Given the enforced ranges, d*q has magnitude at most 2^35; all affine
expressions and p-products have magnitude less than 2^37. Thus these integer
identities do not wrap in centered Goldilocks under those range assumptions.
This is an argument for this component's declared ranges, not a global bound
for the Transformer or a production audit.

Evidence:

- One actual backend roundtrip over 256 lanes, including serialization; missing
  one required component is rejected. Experimental backend parameters use
  32-bit security and are not production parameters.
- An independent Python integer oracle matches 32,800 signed numerator /
  denominator combinations. A separate test checks 100 generated block traces
  fit this component and produce the same rounded values. The first 256
  recorded divisions of one block forward also pass the standalone component
  proof; their commitments are not connected to the block graph. These are not
  a proof of all block wiring.
- One debug run: 0.130 ms compute, 31.03 ms column commitments, 17.46 s
  proving, 2.19 s verification, 2,911,136-byte serialized component proof,
  peak process RSS 16,212 KiB. These times do not include a Model-level Commit
  or represent the cost of the full Transformer.

Reproduce using isolated Cargo paths and the locked offline dependencies:

```sh
cargo test --offline --locked -p zkie-graph --lib variable_rne_research -- --nocapture
cargo build --offline --locked -p zkie-graph --example variable_rne_rows
python3 research/step41-rne/check_division.py target/debug/examples/variable_rne_rows
cargo test --offline --locked -p zkie-poc-mul --test v13_block_variable_rne
```

The component is not yet a graph OpNode and is not connected to the
Transformer's inputs, static commitments, other relations, request context or
proof verifier. LayerNorm square roots, lookups, attention and the complete
four-stage Model remain outstanding.

A generic composable graph test now joins the bounded variable division and
floor-root relations through a Virtual DataNode. Both inputs and both outputs
are authenticated at routed claim points; the proof roundtrips through the
graph serializer, and an altered output is rejected. This is a two-relation
graph, not a complete LayerNorm, attention, or Model proof.

```sh
cargo test --offline --locked -p zkie-graph --lib root_div_graph_tests -- --nocapture
```
