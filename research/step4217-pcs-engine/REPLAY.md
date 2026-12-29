# Reproduction and evidence inventory

Execution source: 0c874ffce6cba862b264dde3cd7ad3ae9965b2e9.
Tree: 028ad5637ecf6c7a8d3a7fccf252d37c70ea72e8.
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

## Errors retained

- Registry extraction omitted the verifier export; corrected.
- Static binding serialization used an ID wrapper instead of its bytes; corrected.
- A shared committed-Range protocol binding was mistaken for a unique logical
  source; integration rejected it. Committed-input paths now keep separate ready
  groups instead of content-based identity inference.
- Default-parallel Workspace had two shared-counter assertions reset by another
  test. All three affected tests passed serially; final full Workspace uses
  the serialized harness.
- Cross-context serialization is a binding barrier. A focused regression compares
  opening bytes and the next challenge with the immediate path. Earlier
  context-drop-only experiments are not final evidence.
