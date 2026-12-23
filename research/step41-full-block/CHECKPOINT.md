# Reduced fixed-Q8 Transformer block checkpoint

The final linked-table Model and saved-proof verification results supersede
the in-progress status below; see RESULTS.md. This file retains earlier
checkpoint and failure history.

The packed graph implements two LayerNorms, Q/K/V projections, two-head
causal Attention, output projection, both residual additions, the 4-to-16 MLP,
GELU and the 16-to-4 projection. The same seed's integer reference agrees at
all 13 named stages and all six valid Attention rows. It uses sequence length
3, hidden size 4, two heads, 16-wide expansion, generated weights and fixed Q8.

A pre-static-terminal version of this whole graph produced a real backend proof,
verified it, serialized and reverified it, and rejected a changed output. The
proof was 63,442,490 bytes; node-level timings and whole-command memory are in
the included log. This is not itself the unified Model acceptance.

The unified integer Model now commits static tensors, freezes per-port integer
intervals and precision into the graph identifier, computes its own witness,
keys its reusable context to the exact input, and uses the same generic graph
for proof and verification. A first full Model run passed Commit, Inference,
Prove and Verify, with a 63,442,503-byte proof, but its overall test failed
while constructing a malformed opening fixture. That failure log is retained.
The corrected fixture swaps two real terminal openings and passes a separate
graph-level rejection test. Final Model regression and wider tests remain
in progress; do not treat the first run as full acceptance.

The claim framework includes optional transcript-bound merging and a tested
uniform-Boolean guard that authorizes a runtime inactive edge. Its static graph
and rules remain verifier-owned; the guard claim is still authenticated. This
example does not by itself cover arbitrary conditional relations. Per-port
identities and active Claim counts remain subject to the documented reviewed
relation and terminal assumptions.

The static interval analysis uses deterministic arithmetic and the verified
nonlinear component bounds. It checks that propagated intervals fit within a
centered 2^60 envelope; it does not prove every syntactically accepted input
satisfies the narrower domains of every nonlinear research component.
All measured proofs use 32-bit experimental parameters; there is no production
security or float32 equivalence claim.

Committed logs replace private workspace and target paths with placeholders
and trim trailing empty lines.
Original log hashes are listed separately; the original files remain in the
authorized test environment.

```sh
cargo test --offline --locked -p zkie-poc-mul --test v13_full_block_graph
cargo test --offline --locked -p zkie-poc-mul --test v13_full_block_model
cargo test --offline --locked -p zkie-graph --lib runtime_inactive_tests
```

The complete packed graph was also compared directly to the independent Python
integer replay: 20 seeds, both generated and independently generated inputs,
and all 520 stage vectors matched. This is numerical evidence and does not
replace proof verification.

```sh
cargo build --offline --locked -p zkie-poc-mul --example step41_full_graph_rows
python3 research/step41-numeric/reference.py target/debug/examples/step41_full_graph_rows --seeds 20
```
