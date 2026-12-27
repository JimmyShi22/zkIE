# Packed fixed-Q8 linear graph checkpoint

A generic composable graph performs a 3-by-4 input times 4-by-16 weights,
nearest-even division by 256, and bias addition. Its lane layout uses four
feature bits, two summation bits and two row bits. The test checks all 48
meaningful outputs and their repeated lanes against an independently written
integer calculation. Row 3 is padding.

The same graph produces and verifies a real proof, serializes it and verifies
it again, and rejects an altered output. The serialized proof was 2,975,607
bytes in this debug test. This is a standalone linear subgraph with experimental
32-bit proof parameters. It does not establish full Transformer Model execution,
static weight management, global no-wrap bounds, or complete claim semantics.

```sh
cargo test --offline --locked -p zkie-graph --lib packed_linear_tests -- --nocapture
```
