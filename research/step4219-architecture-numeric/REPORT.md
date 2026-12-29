# Step 4.2.19.1 — Architecture cleanup acceptance

Organization-only changes are complete and tested. The sole formal entry is
`Gpt2Block`; Node APIs, lifecycle, numeric configuration, protocol labels,
Transcript operations, v39 encoding and DAG identity are retained. Numeric
rotation research is a separate .19.2 submission and is not a production change.

## Source and scope

Base: `961bddbcc2db3a623e300022acd3d975326a52ec` (merged upstream V2).
Executed model source: `0221aa8ba655271167d25e6e30d9eef97d57dc2a`, tree
`f509133e14e6397446ae5831a9369ec984f0071f`. Later acceptance commits contain
reports/aggregate evidence only. Workspace ran at `beb8150dc4a7107c6c583125b24afada63b91969`;
its Rust/Cargo/test source is identical to the executed source. Independent .2
research files were present but untracked and were not linked into the model.

`model/block.rs` decreased from 1,779 to 152 lines, with private types, builder,
commitment, compute, prove, verify, publication and serialization modules.
Feature-gated research/legacy helpers and format tests have separate files.
The only Model implementation remains in block.rs. See [STRUCTURE](STRUCTURE.md)
for the responsibility map, reuse audit and explicit remaining composition code.
Core/Graph/Engine source, configuration and dependencies were not changed.

The 21 old fixture tests retain assertions and ignored status: 11 legacy Softmax
component tests and 10 full-Block tests now have accurate target names. The
500-token entry no longer says “60”. Historical commands remain reproducible
at their pinned commits; [REPRODUCE](REPRODUCE.md) maps current entry names.
Shared integer kernels moved byte-for-byte to research/common; historical
imports remain available. Shared log parsing and launch tooling do not select
numeric/security parameters. Historical reports/conclusions are unchanged.

## Actual final model run

Real GPT-2 124M Block0, L500/T512, original fixed weights/input, WHIR target90,
PoW17, cap26, CPU0–63/PCS64, other computation serial, Release. One full model
proof was generated after final source freeze; its saved bytes were verified in
a separate process. The original .11 v39 proof was also loaded unchanged by the
new verifier in another process. All three commands exited0.

| Metric | .11 baseline | .19.1 |
|---|---:|---:|
| Commit seconds |1.600134|1.576168458|
| Inference seconds |17.872775766|17.325182699|
| Prove seconds |68.414898355|68.718191088|
| Verify seconds |1.565927082|1.555461449|
| Proof bytes |1,980,399|1,981,743|
| Normal peak KiB |9,535,860|9,535,900|
| Static / dynamic physical Commitments |1 /4|1 /4|
| Physical Openings |5|5|
| Dynamic logical polynomials |515|515|
| Opening Claims |1,025|1,025|

Prove increased0.303293s (0.44%), Verify decreased0.010466s; one sample is not a
statistical performance conclusion. No material regression is shown by this
measurement. Normal peak differs by40KiB. Inclusive component timings and all
raw counters are in [results](results/model-results.csv); nested timers must
not be added to obtain total time. Dynamic PCS Commitment12.399131s, Opening
26.627199s, Range9.197177s, Merge2.520744s are inclusive scopes within Prove.

The 1,344-byte fresh-file difference is entirely PCS Batch bytes:
734,506→735,850. Sumcheck205,336, GKR942,056, Range17,428, Opening Marker4,100
and Other76,973 are unchanged. These disjoint categories sum exactly to the
file size; [byte comparison](results/serialization-comparison.csv) records this.
No wire-format saving or byte-identical fresh randomized proof is claimed.

## Compatibility and functional evidence

The old v39 file remains SHA256
`7f91fa252fa80e31d7ccb90e6bd26e0ecd3c18c4172e00eb96748b6070172d4f`.
It passed the current formal saved-proof verifier without conversion. The new
proof SHA256 is `fb86d5b9f1ecb3be39077cf5bd74c9c64752f2ff8f64c2a76b52a6d66c605fd1`.
Publication bytes, publication identity, Q12 public input/output and length/bucket
files are byte-identical to .11. DAG remains
`2dd534d5dd70bf6ad1c877391d47a2f20d642f6bf94b110c358e64c7ecc23ee4`.
All58 weight/input/table/reference fixture hashes were checked.

The actual entry compared 11 saved stage arrays, 1,572,864 GELU elements and
393,216 final output elements exactly, including the existing declared
Mask/Padding comparison convention. This is not a claim about unused internal
masked values outside that convention. Existing proof mutation controls41,
rounding/configuration, weight, length, padding, output, cross-context and PCS
parameter controls completed. [Functional records](results/functional-checks.csv)
preserve the emitted checks. Claim/request counts remain1,025/936, one dynamic
seal, no late sources and zero immediate Openings. These are functional results,
not a new security audit; the separate human binding Review remains pending.

## Tests and preserved failure

- Workspace actual run:384 passed,0 failed,58 explicitly ignored across119 test
  targets, exit0. `cargo test --workspace --all-features --release --locked
  --offline -- --test-threads=1`.
- `cargo fmt --all -- --check`: exit0.
- Default-feature Release test target compilation: `cargo test --workspace
  --release --no-run --locked --offline`, exit0. This is reported as compilation,
  not another executed suite.
- Existing .18 numerical tests after common-kernel move:7 passed.
- Final full model, new proof independent replay and old v39 replay: each1 passed.

The initial split compile failed E0425 at replay.rs:73 because the shared PCS
preflight helper was inaccessible. It moved to fixture.rs with its original
research feature boundary. The original failed log is retained; no assertion
was removed or disabled. Subsequent build, default-feature build and tests pass.

T16/T512 configuration checks in the normal suite remain; this stage's full
proof is only the requested L500/T512 case. No new T64 full proof was run.

## Evidence and reproduction

Internal archive: `/data/zkie/zkie-step4219-evidence/`.
`final512-cap26-90-17/` contains successful proof, public data, publication,
configuration, length/bucket, fixture pins, exact test executable and REPLAY.md.
`SHA256SUMS` pins archive artifacts; `EVIDENCE.sha256` pins raw test/build/replay
logs. Raw weights, token data, large proofs and hidden tensors are not uploaded.
Aggregate metrics, source/tree, file hashes and test counts are committed here.

With the authorized archive environment and pinned toolchain:

```sh
. /data/zkie/zkie-step4219-evidence/final512-cap26-90-17/env.sh
research/common/run_block.sh model
research/common/run_block.sh replay
```

Actual commands used `taskset -c 0-63 cargo test --release --locked --offline
-p zkie-gpt2-124m-block --all-features --test full_block_model` and exact ignored
filters `full_block::lifecycle::real_independent_bucket_model` /
`full_block::replay::independent_bucket_saved_proof_verifier`. Old replay used
its original .11 env with the new executable, leaving the archive read-only.
Do not rerun merely to inspect these records; new execution requires a lease.

## Directory and documentation checks

Start/submission checks followed v1.6, workspace.md and directory-tree.txt.
All new modules follow Models→Engine→Graph→Core; no reverse dependency or new
formal Model was added. README, model README, development/workspace docs and
tracked-file inventory were synchronized. Research helpers remain outside
production, and old POC models retain small-shape/Engine regression purposes.
Gist rules were appended at revision
`0a593021afe36845b58f3010eb9a508fb1514c33`, with the prior byte prefix checked
unchanged and remote readback verified. Final stage conclusions are appended
separately. No old Gist text or historical result was rewritten.
