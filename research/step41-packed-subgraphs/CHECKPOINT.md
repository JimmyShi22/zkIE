# Packed causal Softmax and LayerNorm subgraphs

The causal Softmax graph matches all six rows from seed 7 of the existing
deterministic block, including the actual per-row score and probability
integers. It routes mask, row maximum, centered EXP lookup, row sum and rounded
division through the generic Engine. The first LayerNorm graph matches all 12
same-forward output integers and proves mean, variance, square root, normalization
and affine calculation. Both use fixed Q8, research 32-bit parameters, real
component proofs, serialization, and altered-output rejection.

In debug tests, Softmax without claim merging took 230.11 s to prove and
27.97 s to verify with a 37,413,489-byte proof; the merged variant took
51.58 s and 6.29 s with an 8,399,567-byte proof. The former is the archived
pre-refactor test run; its test name was later split into merged/unmerged
variants. The merged command's measured child-process peak of 537,960 KiB
includes Cargo compilation, so it is not a proving-only memory measurement.
LayerNorm took 82.54 s to prove and 9.96 s to verify, with a 13,235,666-byte
proof. These are subgraph results, not four-stage Model benchmarks.

The committed logs replace local workspace and target paths with placeholders;
the original logs remain in the controlled test environment. Static input/table
roots are verifier-owned in the experiments. The complete block, globally
enforced numeric domains, remaining claim cases, and Model acceptance remain
unfinished.

```sh
cargo test --offline --locked -p zkie-poc-mul --test v13_packed_softmax_graph
cargo test --offline --locked -p zkie-poc-mul --test v13_packed_layernorm_graph
```
