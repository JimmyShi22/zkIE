# Step 4.1 numerical Transformer checkpoint

Status: partial numerical engineering, **not Step 4.1 acceptance**. This is a
fixed-precision experimental forward pass dispatched by the existing generic
serial engine over a compute-only dataflow graph constructed on each run.
The graph is not yet a compiled, approved Proof DAG. It neither implements the complete
Model contract nor emits or verifies a proof. No claim-closure conclusion is
made. Commit/Prove/Verify, a compiled numeric-port Proof DAG, no-wrap
constraints and proof-size measurements remain open. The existing proof
components are untouched; they are not represented as proving this block.

## Model and fixed integer rules

Three tokens, hidden width four, two heads of width two, and MLP width sixteen.
The dataflow has pre-LN1, independent Q/K/V projections, causal per-head
attention, output projection, residual, pre-LN2, expansion, GELU, projection,
and the final residual. Matrices, biases, LN affine weights and the generated
input are reproducible pseudorandom signed integers. This is an experimental
shape; it is not a real GPT-2 weight or input.

All activations and parameters use Q8. Division rounds to nearest, ties to even
for both signs. Matrix products are accumulated in i128 and rounded once per
output. LayerNorm uses a rounded mean, rounded variance, fixed epsilon 256 in
Q16, floor integer square root, then separately rounded normalization and
affine multiplication. Attention divides scores by floor(sqrt(head_width) *
256), uses only earlier tokens and the current token, and independently
rounds probabilities; their sum is not forced to exactly 256.

The exponential approximation is the fixed recurrence t[0]=65536,
t[i]=RNE(t[i-1]*61566/65536), i=1..128. After subtracting the row maximum,
the Q8 distance is rounded to a 1/16 grid; distances strictly above 8 become
zero. GELU is the explicitly listed 17-entry Q8 table with integer linear
interpolation and constant-zero / identity tails. These are defined
experimental numerical functions, not certified correctly rounded exp/GELU
or float32 equivalence. No claim of quality relative to native GPT-2 is made.

The caller may use the generated input or supply a 3x4 Q8 integer input in
[-32,32]. Stage outputs are checked against a broad absolute integer limit;
intermediate arithmetic uses i128. This numerical check is **not** a
Goldilocks range proof or a global soundness bound. The other sample-dependent
bounds and all table/range/conversion constraints required for a proof remain
to be designed and checked.

## Evidence and reproducibility

Use an isolated test machine with the existing locked Cargo dependencies:

```sh
cargo test --offline --locked -p zkie-poc-mul v13_block_numeric
cargo build --offline --locked -p zkie-poc-mul --example step41_numeric
python3 research/step41-numeric/reference.py target/debug/examples/step41_numeric --seeds 1000
target/debug/examples/step41_numeric 7
```

Set CARGO_HOME and CARGO_TARGET_DIR to the isolated paths used on the test
machine when appropriate. The Python implementation independently computes
all integer operations with arbitrary-precision integers and math.isqrt.
It compares all 13 recorded vectors for both the generated and independently supplied input for every seed; it does not use the Rust
intermediate outputs as input. See reference-results.txt, seed7-stages.txt
and seed7-timing.txt. These seeds are regression samples, not exhaustive
coverage or a proof of numerical quality. Timing is one debug build sample,
including per-stage overhead and compute-graph construction; it is not a production benchmark.
Memory usage and Commit, Prove and Verify timings are not measured.

The next engineering work must integrate the block into the unified Model,
compile approved numeric port specifications, implement the missing fixed-point relations,
and complete all four phases and their benchmarks. Step 4.2 is not started.
