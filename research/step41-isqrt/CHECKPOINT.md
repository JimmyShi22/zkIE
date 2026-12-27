# Step 4.1 bounded integer square-root component

This standalone research component composes existing committed range, linear
and multiplication relations for 256 floor-square-root lanes. The future
Transformer graph must bind its radicand and root commitments; passing this
component does not prove a complete LayerNorm or Model.

For each lane it checks `s2 = s*s`, `low = t-s2 >= 0` and
`high = s2+2*s-t >= 0`. These imply `s*s <= t < (s+1)*(s+1)` in the
declared integer ranges: `0 <= t < 2^40`, `0 <= s < 2^20`, and
`0 <= low, high < 2^21`. The intermediate product is less than 2^40 and
affine expressions have magnitude below 2^42, so they do not wrap in centered
Goldilocks given those enforced ranges. This is a component-specific argument,
not a global model bound or production audit.

Evidence:

- One real 256-lane backend roundtrip and serialization, plus boundary tests;
  an omitted linear relation is rejected. Parameters are experimental
  32-bit security.
- An independent Python oracle checks 11,568 square-neighbor/boundary cases.
  A separate test checks 100 generated block traces, and the seven roots from
  one block forward pass a standalone component proof, padded to 256 lanes.
  The commitments are not yet linked to the block graph.
- One debug run: 0.118 ms compute, 11.97 ms column commitments, 10.50 s
  proving, 1.11 s verification, 1,470,826 serialized proof bytes and 11,564
  KiB peak process RSS. This is not a full-Model benchmark.

```sh
cargo test --offline --locked -p zkie-graph --lib isqrt_research -- --nocapture
cargo build --offline --locked -p zkie-graph --example isqrt_rows
python3 research/step41-isqrt/check_roots.py target/debug/examples/isqrt_rows
cargo test --offline --locked -p zkie-poc-mul --test v13_block_isqrt
```

The component is not yet an OpNode in the block Proof DAG. Request binding,
remaining LayerNorm relations, lookups, attention, claim closure and the
four-stage Transformer Model remain incomplete.
