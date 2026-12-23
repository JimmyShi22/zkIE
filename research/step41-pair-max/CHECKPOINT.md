# Bounded lane-wise maximum checkpoint

This component computes a lane-wise maximum of two signed vectors in
[-2^30, 2^30). A bit selects the branch, with nonnegative branch gaps and
affine/product checks. Given the enforced ranges, the intermediate magnitudes
are below 2^32 and cannot wrap in Goldilocks. It complements the existing
single-row maximum component; it does not implement a complete row maximum,
causal mask, or Softmax.

A 256-lane real proof and serialization pass, including equal, adjacent and
range-endpoint values. A generic one-node graph test opens both routed inputs,
roundtrips the proof and rejects altered output. In one debug run the component
proof took 9.29 s, verification 1.00 s, and serialized size was 1,332,194
bytes. Parameters are experimental 32-bit security; full-model cost is unmeasured.

```sh
cargo test --offline --locked -p zkie-graph --lib pair_max_research -- --nocapture
cargo test --offline --locked -p zkie-graph --lib pair_max_graph_tests -- --nocapture
```
