# Step 4.1 fixed Q8 GELU component

This standalone 256-lane component checks the numerical block's three branches:
zero at or below -1024, identity at or above 1024, and the table interpolation
with nearest-even division by 128 between them. Its input and output commitments
must be linked to the Model, and the verifier must bind both approved table
commitments. These links and the full MLP proof are not yet implemented.

The component constrains the input to [-2^30, 2^30], uses one-hot branches and
nonnegative gaps for the exact branch boundaries, and constrains the middle
index and remainder to 4 and 7 bits. Given the fixed tables, all signed
intermediates have magnitude below 2^56, so centered Goldilocks arithmetic
cannot wrap. This argument applies only to this component and approved tables.

Evidence:
- A real standalone proof, verification and serialization pass, and a missing
  multiplication proof is rejected. Parameters target only 32-bit security.
- An independent integer oracle checks 8,195 grid and endpoint cases. The
  numerical component agrees with all 4,800 expansion elements in 100 seeded
  block forwards; one forward's 48 elements pass the standalone proof padded to
  256 lanes. No commitment is yet linked to the block DAG.
- One debug run: 0.324 ms compute, 9.59 ms external commitments, 21.86 s prove,
  2.68 s verify, 3,586,636 proof bytes. Peak memory was not measured for this
  run. These numbers are not a full-Model benchmark.

```sh
cargo test --offline --locked -p zkie-graph --lib q8_gelu_research -- --nocapture
cargo build --offline --locked -p zkie-graph --example q8_gelu_rows
python3 research/step41-q8-gelu/check_gelu.py target/debug/examples/q8_gelu_rows
cargo test --offline --locked -p zkie-poc-mul --test v13_block_q8_gelu
```

The generic composable research graph now has a GELU relation. A separate
one-operator test starts from the terminal input, computes the output, proves,
serializes and verifies the routed claim, and rejects an altered output. Both
approved table roots are verifier-owned relation configuration; the input and
output commitments are opened at the routed claim point. This test is not a
complete MLP or Transformer graph, and the plan still has the claim-routing
limitations described in the claim checkpoint.

```sh
cargo test --offline --locked -p zkie-graph --lib gelu_graph_tests -- --nocapture
```
