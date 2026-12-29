# Step 4.2.17.7 — immutable layouts and dictionary proof archive

Status: both requested full-model runs and independent replays passed. Production/test source frozen at
`d8575d429c2a4847b8f671587c4d9c8f89fbd79c`; parent baseline
`ad7b42bca329c2d9f9916485bbeaafb5a2c981d2`. Later report commits do not
change the tested source. PR #56 remains Draft; human binding Review is separate.

## Implementation

Core `pcs/whir/layout.rs` supplies Arc-backed immutable layouts and an explicitly
scoped archive dictionary. Root/View cloning shares the immutable allocation.
Canonical Vec<Shape> serialization stays unchanged outside archive encoding,
including published commitments, physical keys and transcript messages.

Model wire v35 stores one dictionary and a compact body. Layout references are
u32 indices in deterministic encounter order. Graph `claim/layout_archive.rs`
transcodes embedded Graph blobs into transport v12 within the same dictionary;
decoding restores canonical Graph v11 blobs before existing verification. No
Node or Engine interface, challenge-generation code, numerical configuration,
protocol label, default parameter or computation/proof relation changed.

Invalid/duplicate/unused layouts, missing/out-of-range references and trailing
bytes are rejected. Layout shapes use the existing checked domain validation.
The formal Model reader rejects v34 and other envelopes. Archived v34 is readable
only through a named, feature-gated research method; v32 archive admission retains
its prior contract. This is explicit wire incompatibility, not automatic fallback.

Root/backend/manifest identity fields remain intact. Their smaller possible
savings were not necessary for the principal Layout result, and no unrelated
format redesign was included. Logical polynomials are not merged by equal bytes.
Canonical opaque Graph blobs still contain expanded layouts in memory; this work
does not claim that all proof object memory is globally interned.

## Existing-file codec checks (not new model benchmarks)

Both saved v34 proofs were decoded by the research reader, encoded as v35,
read by the formal v35 entry and reserialized. The complete restored canonical
body matched the old body byte for byte. New encoding was deterministic on
round trip. The disjoint serializer accounting exactly matched file length.

| Bytes | cap26/17 | cap30/28 |
|---|---:|---:|
| Saved v34 | 3,867,994 | 7,786,719 |
| Reencoded v35 | 2,928,756 | 1,494,177 |
| PCS Batch | 1,740,592 | 304,345 |
| Opening Marker | 3,464 | 3,464 |
| Sumcheck | 829,728 | 829,728 |
| GKR | 44,656 | 44,656 |
| Range excluding nested categories | 61,878 | 61,878 |
| Other including dictionary/envelope | 248,438 | 250,106 |

These measurements use existing proofs; new full-model timings and artifacts are
reported separately below after completion. Dictionary storage is included once
in Other. Category sums are disjoint; protocol timing scopes can be nested.

## Validation and final runs

The frozen source completed Workspace **372 passed, 0 failed, 57 explicitly
ignored** across 117 reported targets; no existing test was newly ignored. The
new saved-file codec test is explicitly invoked separately. Release test-target
compilation, fmt and eight PCS terminal tests passed. Both real-model tests and
separate saved-proof verifier processes exited 0. Each model run executed 41
existing proof mutation controls, configuration checks and stage-by-stage integer
reference comparisons, including final Q12 output and Padding/Mask. The 58 fixture
pins were rehashed for each case. See results/validation-summary.json and
functional-checks.csv for exact markers and commands.

The first Model test filter matched zero tests; it was corrected and rerun.
Two Model format tests, the explicit saved-file test and three Core layout tests
passed. Existing Graph wire tests also reject v12 outside the archive context.

### New full-model measurements versus v34

Release, CPU0–63, PCS64, other operations serial; L500/T512, target90 and fixed
PoW budgets. Targets are backend parameters, not a whole-system security claim.

| Metric | v34 cap26/17 | v35 cap26/17 | v34 cap30/28 | v35 cap30/28 |
|---|---:|---:|---:|---:|
| Commit s | 1.579028 | 1.561724 | 1.586506 | 1.595888 |
| Inference s | 17.599500 | 18.694223 | 18.634006 | 18.787902 |
| Prove s | 223.401562 | 223.656932 | 430.240118 | 468.965969 |
| Verify s | 1.517275 | 1.518116 | 3.207708 | 3.192094 |
| Proof bytes | 3,867,994 | 2,928,180 | 7,786,719 | 1,494,369 |
| Normal peak KiB | 26,166,820 | 26,190,928 | 52,851,680 | 52,971,528 |
| Prove PCS Commit s | 39.073508 | 39.395312 | 71.392418 | 72.196099 |
| Prove PCS Opening s | 76.903949 | 77.046359 | 247.533673 | 286.883447 |
| PoW grinding wall s | 0.527820 | 0.458317 | 108.934029 | 148.017691 |
| Grinding calls | 223 | 223 | 44 | 44 |

Physical static/dynamic Commitments remain 1/11 and 1/1; physical static/dynamic
Opening groups remain 1/11 and 1/1. Logical static/dynamic polynomials remain
32/626, requests866, immediately executed openings0, one dynamic seal round.
Range92 and Merge583 are unchanged. Detailed layouts retain the same domains and
Padding: cap26 dynamic native675,955,712 / physical679,477,248; cap30 native
675,955,712 / physical1,073,741,824. No PCS obligation was removed.

Full-model proof savings are 939,814 bytes (24.30%) and 6,292,350 bytes (80.81%).
The small differences from saved-file reencoding are in the PCS Batch bytes;
parallel grinding may select different valid witnesses. The non-PCS categories
match the codec-only measurements above. Full new counts/percentages sum exactly
to each saved proof file in serialization-bytes.csv.

cap26 Prove increased0.255s. cap30 increased38.726s; its Opening time increased
39.350s and measured grinding time increased39.084s. Grinding is included in
Opening/Prove, so these must not be added. These are single runs with random
search costs; they do not establish a serialization-induced speed regression or
a speed improvement. RSS changed +24,108 / +119,848KiB; no measured peak-memory
reduction is claimed. Arc ownership tests demonstrate layout sharing, not a
whole-model memory saving. Whole-test RSS/CPU including controls and normal HWM
are separately recorded in model-results.csv.

Both DAG identities match the corresponding v34 baselines exactly. Static
publication/configuration and canonical encoding remain unchanged; wire bytes are
intentionally incompatible at the formal v35 entry. No v34 proof is silently
accepted. The explicit archive round trip establishes byte-preserving restoration,
while both newly generated v35 proofs were actually replayed and verified.

Internal evidence directory: `/data/zkie/zkie-step42177-evidence`. It retains proof
and publication bytes, pinned public input/output, length/bucket, env/commands,
fixture checksums, normal/negative/replay logs and executable hash. Its manifest
is mirrored as results/EVIDENCE.sha256. Source tree is
`b6d0d045e904b71e8f6915e1efc03660b6d5b4da`. Only aggregate records are committed;
raw model data and proof archives stay on the leased machine. README gives the
actual model and replay entrypoints. This stage does not run T64, extra samples,
or any new binding-mechanism review.

## Architecture and scope

Checked Gist v1.6 revision `652088e0d25cb87623e2688a5bf69d307acbcc7f`,
workspace architecture, directory inventory and guide. Core owns generic storage
and encoding; Graph owns embedded Graph adaptation; Model selects its envelope;
Engine remains unchanged. Rust files match modules and the directory inventory
is updated. No new architecture norm or Gist edit is required. Default numeric
parameters, mathematical relations, model integer output and independent buckets
are retained. No claim is made that routine tests conclude the outstanding human
binding Review. The next stage benchmarks only the requested Softmax ranges.
