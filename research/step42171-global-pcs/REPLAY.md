# Reproduction and evidence inventory

Execution source: b973fa208c95adb8241eb17561bdc2ee5b56332d.
Tree: 29907b1384b13d9175c7d38a6f4ba77fc92e9fbe.
Use the preserved internal evidence bundle with each case environment file.
Raw proof/data are intentionally not added to Git. The bundle contains each
publication, publication identity, saved proof, frozen environment/source pins,
run/replay logs, process usage, input/reference checksums and manifests.
Private machine locations remain in that bundle.

## Workspace

```sh
cargo fmt --all -- --check
cargo test --workspace --all-features --release --locked --offline -- --test-threads=1
```

Harness serialization is required for existing process-global metric assertions.
PCS worker count remains configured separately. No regular test was made ignored.
Existing explicitly ignored fixture/long tests remain reported as ignored; the
four real cases below are run explicitly.

## Real Model and independent replay

Load the case's internal env.sh, which pins inputs, weights, table, integer
references and distinct output archive paths. Use the frozen source and existing
vendor/toolchain environment:

```sh
taskset -c 0-63 cargo test --release --locked --offline \
  -p zkie-gpt2-124m-block --all-features --test causal_softmax_model \
  real_60_independent_bucket_model -- --exact --ignored --nocapture
taskset -c 0-63 cargo test --release --locked --offline \
  -p zkie-gpt2-124m-block --all-features --test causal_softmax_model \
  independent_bucket_saved_proof_verifier -- --exact --ignored --nocapture
```

The historical entrypoint name contains 60; the T512 environment supplies L=500,
T=512. It calls the formal Gpt2Block lifecycle. The second command starts a new
process and reads the saved publication/proof; it does not regenerate a proof.
Check crates/models and Cargo metadata unchanged between execution and report
commits. Historical proof archives remain separate and require their old verifier.

Release; CPU 0–63; PCS64, remaining compute serial; backend targets 32/10 and
90/17. These are backend targets, not an assertion of whole-system security.


ZKIE_MAX_STACKED_VARIABLES is20 for32/10 and23 for90/17 in these four cases. It must match the saved publication; worker count remains64. Use each case's replay-env.sh to resolve archived immutable fixture files. Verify EVIDENCE.sha256 and the private bundle SHA256SUMS first. Earlier version30 proofs are archived separately; this version31 verifier is not a migration tool for old transcript bytes.
