# Two causal rows: research checkpoint

This is a restricted integer Model, not full Step 3 acceptance. It proves two
public scalar queries against 256 shared one-dimensional keys and values. A
single 512-element relation covers both score rows and one relation covers both
masks. Authenticated 512-to-256 projections connect each row to its own
Softmax and dot-product relations. All components are bound to a common digest
of the registered graph, request, public output and committed intermediate
roots before their challenges. Explicit transcript edges route the binding
material to the operator transcripts. The research components have not received an
independent protocol review.

Compute, Prove and Verify use the graph Engine and the same fixed topology.
The integer execution context is reusable only for the exact request. The
fixture checks a 128-valid row against an independently generated integer
vector and a 256-valid uniform row against the exact expected probability. It
also checks the attention dot products, independent proof deserialization,
changed outputs and changed mask. The proof is a single serialized object;
the per-row Softmax and dot reductions remain separate.

The final single-threaded test run on the designated test machine produced:
Commit 11.89 ms; Inference 4.12 ms; Prove 85.82 s; Verify 10.36 s;
serialized proof 13,738,292 bytes; process VmHWM 53,616 kB. The log SHA-256 is
340822599ddad62418d3196f390a5fa7e11e3824a2eacb58508a05980c60d28e. These are one run, with 32-bit
research parameters, not performance or security claims for production.
Prove reused the inference witness and did not include Commit or Inference.

Run with the designated test-machine coordinator authorization:

```sh
cargo test --offline --locked -p zkie-poc-mul --test v13_two_query_research -- --nocapture --test-threads=1
```

The test machine retains the run log and the earlier real-capture results.
The prior full-sequence numerical checks covered 512/1024 rows across both
layers and all heads, but they did not prove those full sequences. The model
has one-dimensional scores; its separate capture experiment uses quantized
captured scores as keys and query 1. It does not prove native GPT-2 QK or
capture a native attention kernel. These checks do not establish an FP32
error bound.

Remaining gaps include broader coverage beyond the restricted public-input
integer Mul, AddMul and Linear Lookup POCs; independent review of the boundary audit and of internal component Claims
and transcript dependencies; an independently
reviewed integer execution and proof relation; broader integrated Model
coverage and final acceptance. Static numerical budgets describe exact integer
execution, not a certified native FP32 bound. See MODEL.md for the one-row
configuration, bounds and reproducibility instructions.
