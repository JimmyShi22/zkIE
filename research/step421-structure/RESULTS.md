# Step 4.2.1: workspace organization and saved-proof compatibility

Baseline: `358fda077d68e35afbc72cd77cb18d6a5aad30c9`. This is an organization-only change: it does not intend to change the integer rules, protocol versions, transcript domains, claim obligations, precision, proof encoding or security parameters. The earlier LayerNorm performance results and original proof remain historical evidence; no new performance comparison or proof generation at 64 tokens was performed.

## Migration

- Core groups polynomial, transcript, PCS and protocol sources by responsibility; existing public protocol names and versioned layouts remain available without duplicate implementations.
- Graph moves topology to `graph.rs`; node, numeric, claim, edge and plan sources are grouped by responsibility. LayerNorm is under `node/op_node/layer_norm`, with separate compute, prove, verify and relation-assembly files. The former `composable` and top-level `relations` directories are removed. Existing graph-bound protocol adapters remain in Graph.
- Engine groups its context and verifier under `execution`, serial scheduling under `scheduler`, and timing under `metrics`. The execution interfaces and responsibilities are unchanged.
- The real-input model has one `model::LayerNorm` and one shape-configured graph. The independent integer reference and the earlier two-token graph comparison helper are now test-only; the latter remains solely to preserve useful historical tests. Node configurations are in `config.rs`.
- README, architecture and development guides, plan, file inventory and historical-material index document the new organization. Prior reports and evidence remain available. The earlier reproduction script uses the new graph-test module path.

The generic graph plan runtime still owns graph-bound execution adapters and uses the existing execution interface. Moving further execution responsibilities into Engine would require interface redesign and is deferred, not represented as complete here. Some historical adapters retain width/version names because their layouts and domains have verification meaning. The documented directory inventory is a file inventory, including tests, fixtures, evidence and research records.

## Verification on final executable source

The source/manifest diff against the baseline had SHA-256 `1fb36473a5f95e4d9c96d9d95d4efd2a01c9e13c3d0a2af6efe8e2acb18205fb`, computed as `git diff --cached --binary HEAD -- crates models Cargo.toml Cargo.lock | sha256sum` before the report-only additions. The Workspace Debug and Release test targets compiled with `cargo test --offline --locked --workspace --no-run` (and `--release` respectively). `cargo fmt --all --check` passed.

Focused Release checks passed: Core 5 executions, Graph runtime 18, Builder/protocol versions 6, Engine 6, model/configuration/reference 9, Q12 boundary tests 2, layout 2, and relocated historical test helpers 2. The old two-token saved-proof test and the large 512-token commitment smoke were ignored, as recorded. Historical full-length regression suites and new performance runs were not performed. Negative controls exercised wrong inputs and outputs, changed auxiliary commitments, missing graph/proof items, wrong opening, unsupported layouts and cross-configuration proofs.

The previously saved **same** 64-token Q12 proof was read by the new verifier in a fresh test process, without regenerating it. Its SHA-256 is `1a60506e2db95db9987aef1367157c1e6efc0545cd9165172e0e46567afeda25`; its ProofDAGId is `91a5690f707df1455c8ae67bbb805f3e70b0ecb40888a2cb6791fd111c484a68`. The new verifier accepted the saved proof and checked its identity against its own compiled configuration. The saved proof format and this tested DAG identity are compatible with the baseline. This is evidence for that exact fixture and configuration, not exhaustive compatibility of every possible configuration.

The independent verifier test was run once directly and once through `verify-saved-proof.sh`, both successfully. A baseline/current scan of versioned byte-string labels also matched; that scan is a supplementary check, not a proof of semantic equivalence. Test logs in `evidence/` have local paths redacted; `evidence/SHA256SUMS` hashes the included logs. Experimental security parameters and integer-versus-FP32 limitations are unchanged.
