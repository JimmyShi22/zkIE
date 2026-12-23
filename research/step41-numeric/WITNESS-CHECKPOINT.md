# Step 4.1 integer trace checkpoint

The numerical forward now records each dynamic rounded division with its signed
truncated quotient and remainder, integer square-root inputs and outputs, and
each causal attention row's scores, maximum, exponential values and rounded
probabilities. It retains the weight seed, exact input and existing stage
outputs. The lightweight input-equality method checks those values only.

This is **not** the Engine's request binding, a static commitment, a complete
proof witness, a proof DAG, or a proof. In particular, the trace has no
approved graph/commitment identity and is not consumed by Prove. The static
table construction and all range/rounding relations still need their own
authenticated integration. Timestamps are observational only.

The independent Python replay still matches 26,000 stage vectors across 2,000
numerical forwards. A separate Python checker verifies signed division and
RNE, floor integer roots, and causal row/table values for 200 forwards:

```text
200 forwards: 52800 rounds, 1400 square roots, 1200 attention rows verified
```

Reproduce with isolated Cargo paths and locked offline dependencies:

```sh
cargo test --offline --locked -p zkie-poc-mul --lib v13_block_numeric
cargo build --offline --locked -p zkie-poc-mul --example step41_numeric --example step41_witness
python3 research/step41-numeric/reference.py target/debug/examples/step41_numeric --seeds 1000
python3 research/step41-numeric/check_witness.py target/debug/examples/step41_witness --seeds 100
```

These checks are finite samples and do not certify a global numeric bound or
complete Transformer proof.
