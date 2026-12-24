# Step 4.2.1: Rust module ownership and saved-proof compatibility

Baseline: `6ca80c75ae55d98078d63344e08c8a7d26217520`. The reviewed architecture snapshot identifies revision `5825499fd521e6a5110196c4ebed86bf61bc8290`; the snapshot text has SHA-256 `6ef74195d2642a9d8c2e15f34b92e5118bc8d633260f7140a2a8bd7326d73c43`. No design or engineering-norm change was made. A later unauthenticated direct read returned HTTP 403, so this record does not assert a fresh remote revision check after that response.

This is a structure-only change. It does not intend to change numerical execution, constraints, Claim routing, transcript dependencies, protocol versions, ProofDAGId, proof encoding or security parameters. Port sharing, Claim reuse, fusion, Range and scheduling optimizations were not undertaken.

## Migration

- Core now uses standard modules for polynomial, transcript, PCS and grouped arithmetic, division, lookup, range and sumcheck protocols. No Graph, Engine or model dependency was introduced. The bounded integer Witness types and compute functions for integer square root, floor division, rounded division and pair maximum are defined in Core and used by Graph.
- Graph has no cross-directory `#[path]` or `include!` in its source. Node owns and exports its DataNode and OpNode modules; Plan imports Node interfaces rather than loading their source. The former mixed `op_node/primitive` and `op_node/relations` directories are gone. Related arithmetic, LayerNorm, sqrt, division, maximum, EXP and GELU adapters are colocated by mathematical role.
- Node identifiers and kinds, ports, edges, and terminal Claim checks are in `node`, `port`, `edge` and `claim`. `graph.rs` retains topology and structural validation. `LayerNorm` names the reusable operator; `Gpt2LayerNorm` names the real GPT-2 model.
- README, architecture and development guides, plan and complete file inventory reflect the new layout. Existing reports, data and reproduction entries remain. Width-specific protocol identifiers with actual verification meaning are retained.

The graph-specific proof adapters for the four moved computations still depend on the existing `GraphBoundary`; they remain in Graph. Extracting those proof compositions into a standalone Core protocol would require an interface/protocol redesign and is deferred. The existing Claim serialization still enumerates its proof variants, and the planner still recognizes committed terminal kinds. They are retained to preserve the current encoding and execution semantics; removal is a separate interface-design task. The Node interface still uses the existing runtime Relation contract. These are explicit limitations, not completed generic protocol redesigns.

## Verification

The final executable source and manifests match the tested diff, SHA-256 `2a2cd8c6965525e2f9272f135c913094e4b904201c7dbf8968aed949855ec06a`, computed as `git diff --cached --binary HEAD -- crates models Cargo.toml Cargo.lock | sha256sum` before report-only additions. Workspace Debug and Release test targets compiled with `cargo test --offline --locked --workspace --no-run` and the same command with `--release`. `cargo fmt --all --check` passed. The three framework crates have no source `#[path]` or `include!` occurrences.

Focused Release runs passed: Core 5 executions; graph structure 5, terminal Claim checks 7 and graph runtime 18; the four extracted-compute adapters 8; Builder and protocol versions 6; Engine 6; model integer reference 6 and graph comparison helpers 2. These include functional negative controls for malformed claims, unsupported layouts and proof/version mismatches. No full historical runtime suite, performance regression or new complete model proof was run.

The exact previously saved **64-token Q12** proof was verified in an independent process by the new verifier. It was not regenerated. Its SHA-256 is `1a60506e2db95db9987aef1367157c1e6efc0545cd9165172e0e46567afeda25`, and its ProofDAGId is `91a5690f707df1455c8ae67bbb805f3e70b0ecb40888a2cb6791fd111c484a68`. The prior verification script was also invoked with the same file and passed. This demonstrates compatibility for that saved proof and configuration; it is not exhaustive evidence for every historical proof or configuration.

Versioned byte-string labels matched in a supplementary baseline/current scan; this is not a semantic proof. Evidence logs are path-redacted and hashed by `evidence/SHA256SUMS`. To rerun the saved-proof entry point from the workspace, use `bash research/step421-structure/verify-saved-proof.sh PATH_TO_ORIGINAL_PROOF`; the original proof digest is checked before verification.
