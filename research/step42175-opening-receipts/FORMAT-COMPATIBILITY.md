# Serialization version isolation — limited engineering follow-up

Base: `1a038ce8b7807657737f988230248216857a4130`, PR #56,
`JimmyShi22/zkIE:step4217-pcs-engine` (Draft, base V2).
This follow-up fixes software wire-format admission only. The parent candidate
remains unaccepted: receipt-removal binding awaits human review and the 30/28
full experiment remains incomplete. No full proof, saved-proof replay, remote
machine access, lease request, or mathematical/binding assessment was performed.

## Changes and format contract

| Layer / location | Production entry | Explicit archive entry |
|---|---|---|
| Core `crates/zkie-core/src/pcs/whir/deferred.rs` | `Opening::deserialize` rejects legacy `Deferred` payloads; reconstructed marker retains its existing encoding | `with_legacy_opening_decoding`, gated by `research-test-hooks`, accepts old receipts and rejects reconstructed markers |
| Graph `crates/zkie-graph/src/claim/serialization.rs` | `Proof::to_bytes/from_bytes` writes/requires version 11; v10 is not reused | `research_from_legacy_bytes` accepts versions 1–10 with their existing item/version checks |
| Model `models/gpt2-124m-block/src/model/block.rs` | `Proof::to_bytes/from_bytes` uses `zkie-independent-proof-v34-isolated-opening-format`; rejects original v32 and pre-isolation v33 headers | Existing `research_from_legacy_bytes` remains v32-only, with explicit nested legacy Opening decoding |

Unchanged inline PCS openings remain supported by both decode policies; they are
not old deferred Receipt payloads. The normal entry never automatically falls
back to an archive reader. Merely enabling `research-test-hooks` does not broaden
production decoding. Decode scopes are thread-local, synchronous, nested and
restored on unwinding; production Graph/Model readers explicitly select current
mode. Existing fixed-width bincode, byte limits and trailing-byte rejection are
retained. Graph opaque blobs are checked by their Graph reader when consumed.
Research size accounting dispatches to the matching graph format reader.

The v34 Model envelope distinguishes this change from the already published v33
candidate. Historical v33 files remain reproducible with that historical code;
no new v33 compatibility claim or automatic conversion is made. V32 archive
reading is not a claim that an old saved proof verifies with this candidate.

Only serializers/deserializers, format constants, research accounting dispatch
and format tests changed. Model compute/prove/verify bodies, Context/Transcript,
Claim processing, default execution/security parameters and protocol algorithms
were not edited. New Graph/Model wire headers intentionally change serialized
bytes. No end-to-end byte-equivalence or transcript-binding conclusion is made.

## Actual validation

Executed locally, without a testing-machine lease:

```sh
cargo test --locked --offline -p zkie-core -p zkie-graph -p zkie-gpt2-124m-block --lib wire_format_tests
cargo test --locked --offline -p zkie-core -p zkie-graph -p zkie-gpt2-124m-block --features zkie-core/research-test-hooks,zkie-graph/research-test-hooks,zkie-gpt2-124m-block/research-test-hooks --lib wire_format_tests
cargo check --locked --offline --workspace --all-targets --all-features
cargo fmt --all -- --check
git diff --check
```

Default feature tests: **3 passed, 0 failed**. Research-feature tests:
**7 passed, 0 failed**. Workspace all-target/all-feature compilation, fmt and
whitespace checks: **passed**. Existing unused-import/dead-code warnings remain.
No Workspace runtime regression or Release/full-model test is claimed.

The tests exercise actual Core decode, Graph `to_bytes/from_bytes` and the
public Block `Proof::to_bytes/from_bytes` entry points. Fixtures are deliberately
serialization-only objects, not valid cryptographic proofs. Coverage includes
round trips, old/unknown versions, trailing bytes, nested old Receipt rejection,
explicit archive admission, mislabeled reconstructed markers, production
rejection while inside archive mode, and scope restoration after panic.

`FORMAT-TESTS.txt` records the test names and outcomes. `FORMAT-SOURCE.sha256`
identifies the exact tested executable-source files; subsequent report and
inventory additions do not modify these files. This report has no new performance
measurements and does not upgrade the earlier cap26 evidence to final acceptance.

## Directory and delivery checks

Checked existing workspace architecture, directory inventory and development
guide against Gist v1.6 revision
`652088e0d25cb87623e2688a5bf69d307acbcc7f`, especially §2.2. Core owns the generic
decode policy; Graph owns graph envelopes; Model owns its public file header.
Tests stay in their existing Rust modules under `cfg(test)`; research-only readers
remain feature-gated. No new production module, reverse dependency, engine logic
or Gist edit is introduced. Documentation and the directory inventory are updated.

Keep PR #56 Draft and do not merge. Outstanding binding review and the unfinished
30/28 experiment are unchanged. No testing-machine resource was acquired or used.
