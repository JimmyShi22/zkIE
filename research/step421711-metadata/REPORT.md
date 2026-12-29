# Step 4.2.17.11 — proof serialization and metadata

Draft PR56; no merge. Baseline `510505730f4955f9aaedd52dd546329e730aa855`.
Frozen tested source **`0ad98e562a4978fc07b68068e5ad749874f56b60`**, tree
`7c5dfcd209b246916bb209441354a02657fe80ef`. Later changes contain only reports,
aggregate data, reproduction scripts and documentation. Prior human binding
Review remains pending; these are functional/format tests, not a security audit.

## Result

The final real Gpt2Block L500/T512 run and independent saved-proof replay pass.
Actual proof size is **1,980,399 bytes**, versus .10's2,184,058 bytes. Prove is
**68.414898355s** versus68.065186949s (+0.51%); Verify is1.565927082s versus
1.562556439s (+0.22%). These are single measurements; no statistically established
speedup or regression is claimed. No extra full baseline proof was generated.

A separate **same saved proof** codec comparison isolates actual transport
savings:2,184,058→1,983,087 bytes, **200,971 bytes /9.20%**. The final fresh run
has another2,688 fewer PCS Batch bytes. That run-to-run PCS difference is **not**
credited to metadata optimization. The fresh-file reduction is203,659 bytes/9.32%.

Configuration remains real GPT-2 124M Block0,500active tokens/T512, pinned
inputs/weights, WHIR backend target90/PoW17/cap26, CPU0–63/PCS64, other computation
serial, Release. All58 fixture pins match. Target90 is not a whole-system
security conclusion. Model precision, rounding, integer relations, Node/DAG
interfaces, Mask/Padding, identities and default parameters are unchanged.

## P0: corrected accounting is not storage reduction

The old counter tested Graph archive v12 although the current archive is v14.
Graph now exports `ARCHIVE_VERSION`, used by its writer, reader and Model byte
counter. The untouched .10 saved proof was decoded and counted without proving.

| Disjoint category | .10 original report | Corrected same .10 proof | Same proof encoded v39 | Fresh final v39 |
|---|---:|---:|---:|---:|
| PCS Batch |737,194|737,194|737,194|734,506|
| Opening Marker |2,036|4,100|4,100|4,100|
| Sumcheck |110,696|205,336|205,336|205,336|
| GKR |540,536|942,056|942,056|942,056|
| Range, excluding nested categories |26,644|50,278|17,428|17,428|
| Other |766,952|245,094|76,973|76,973|
| **Total bytes** |**2,184,058**|**2,184,058**|**1,983,087**|**1,980,399**|

Each column sums exactly to its serialized file length. Original .10 evidence
and report remain preserved. The corrected GKR/Sumcheck counts include previously
misclassified LN1/LN2 nested proof bytes; no relation was removed by relabeling.
See `results/category-reclassification-and-savings.csv` and
`results/final-serialization-bytes.csv` for exact values and fractions.

## P1: implemented transport representation

- Engine manifest dictionary stores the request namespace/binding, slots,
  backend keys and source bytes once. The standalone decoder has no input
  Statement, so it retains one exact binding value rather than guessing it;
  existing request validation still receives the reconstructed original value.
- Lowercase64-character digest owners use32 binary bytes, with exact-text
  fallback for other valid generic owners. Group/member order is unchanged.
- Native `Representation.frozen` tuples reconstruct exact source/backend/Shape
  bytes using dictionaries and the existing root layout. The complete tuple is
  checked for exact round-trip equality before selecting this representation;
  other frozen payloads remain opaque. Sources share lossless byte prefixes.
- Global-ready events are recomputed only when the existing backend/ordered-ID
  formula matches the original event exactly. Generic custom events are retained.
- Core archive references exact Commitment Views already in the manifest. The
  saved-proof run contains568 View references and5 explicit Commitment objects.
  Repeated Chunk Range identity-table Views use this same mechanism; unmatched
  commitments remain explicit. These counts are **transport occurrences**, not
  physical PCS execution counts or a content-based logical polynomial merge.

The Manifest decreases216,681→57,178 bytes (159,503 saved); other Commitment
occurrences save41,460 bytes; the outer version string saves8 bytes. Those
non-overlapping contributions total200,971. Dictionary overhead is included.
Shared pool savings are not separately credited again to each consumer field.

Canonical Manifest inventory before compression: namespace20,600; owner37,080;
slot15,450; part2,060; variables4,120; frozen136,507; group backend176; event340;
roots308; vector lengths40 bytes. Compact fields are fully listed in
`results/manifest-archive-fields.csv`: shared-prefix headers/lengths4,464,
suffix bytes21,410, owner records18,540, representation records6,180, namespace/
slot references2,060 each, parts2,060, roots324, plus reference/vector tags.

Final Other76,973 consists of Manifest57,178, layout dictionary/body length8,808,
envelope46, and other component fields10,941. `results/other-by-model-field.csv`
locates the remainder (including LN2, upstream graph and GELU). These smaller
protocol fields are retained; they are not assumed redundant. PCS/GKR/Sumcheck
now dominate size and were not optimized in this transport-only stage.

## Format and canonical compatibility

The production Model admits **v39-manifest-dictionary** only. v38 is read only
through the explicit research reader; older artifacts keep their pinned readers.
Invalid/forward/out-of-range references, invalid prefix lengths, duplicate or
unused dictionary entries, malformed shape mappings, wrong envelopes and trailing
bytes have rejection coverage. Opaque and custom-event fallback round trips are
tested. Scope state restores after failures/unwind.

The full saved .10 proof's canonical serialized in-memory fields are byte-for-byte
identical before and after conversion; all nested Graph blobs return to their
canonical encoding. Its explicitly converted v39 file also passes a **separate
process** actual Model verifier with the original .10 publication and inputs.
Original v38 bytes are deliberately rejected by the current production entry.
This is transport migration compatibility, not direct old-envelope acceptance.

Fresh publication bytes, publication ID, public input/output and length/bucket
files match .10 exactly. DAG remains
`2dd534d5dd70bf6ad1c877391d47a2f20d642f6bf94b110c358e64c7ecc23ee4`.
No proof-mathematics or Transcript protocol version was changed. The outer Model
archive version owns the manifest/View transport context; canonical Graphv13 and
nested layout archivev14 remain as documented in the architecture notes.

## Full-model comparison

| Metric | .10 | .11 |
|---|---:|---:|
| Commit s |1.560143217|1.600134000|
| Inference s |17.720200843|17.872775766|
| Prove s |68.065186949|68.414898355|
| Verify s |1.562556439|1.565927082|
| Actual proof bytes |2,184,058|1,980,399|
| Normal peak RSS KiB |9,655,156|9,535,860|
| Whole-test peak including controls KiB |9,655,156|9,535,860|
| Static / dynamic physical Commitment |1 /4|1 /4|
| Static / dynamic actual Opening |1 /4|1 /4|
| Dynamic logical polynomials |515|515|
| Collected claims / physical requests |1,025 /936|1,025 /936|
| Static PCS Commitment s |0.899856544|0.918783377|
| Dynamic PCS Commitment s |12.347341551|12.443017741|
| PCS Opening s |26.343090737|26.574975001|
| PoW calls / s, inside Opening |95 /.194072345|95 /.196533541|
| Bit Range count / s |44 /9.018715355|44 /9.131154999|
| Merge count / s |200 /2.543784342|200 /2.529392884|
| GKR fraction trees / s |186 /4.289854142|186 /4.523883955|
| GKR layer Sumchecks |3,155|3,155|
| Product Sumchecks |336|336|

Dynamic native217,596,928, physical218,103,808 and padding506,880 slots remain
unchanged. One dynamic seal, no late sources and no immediate Openings. Static
layout is one2^24 root; dynamic layouts are one2^24 plus three2^26 roots.
Native Opening subscopes are static1.751687658s and dynamic24.830303206s; these
instrumentation scopes overlap PCS/Prove timing and must not be added again.
Whole-test CPU647.57% includes serial work and controls, not continuous64-core
utilization. Prove/Verify timer boundaries are the same as .10; file encoding and
loading are outside their method timers. Separate replay elapsed3.675s includes
initialization/loading/verification. See per-node/protocol CSVs for all timings.

## Validation and evidence

- Frozen-source Workspace: **384 passed,0 failed,58 ignored**,118 targets.
 57 are pre-existing explicitly ignored fixture/long experiments; the new saved
 proof census is fixture-gated and was run explicitly. No old test was disabled.
- fmt and default Release test-target compilation pass. The full Model uses the
 all-features Release actual `Gpt2Block` entry.
- 393,216 final Q12 outputs,1,572,864 GELU values and all11 captured intermediate
 arrays match their frozen references exactly, including effective Mask/Padding.
- 41 existing proof mutations, request/length/output/Mask/Padding/PCS/configuration
 controls pass. Existing rounding and range-strategy binding controls remain.
- Independent fresh saved-proof replay passes. Converted .10 saved-proof replay
 passes separately. Final fresh proof census also sums exactly to the file size.
- Seven Engine metadata codec tests, Core reference rejection, Graph version
 constant regression and Model v38/v39 isolation are included in the Workspace.

Fresh proof SHA256:
`7f91fa252fa80e31d7ccb90e6bd26e0ecd3c18c4172e00eb96748b6070172d4f`.
Pinned replay executable SHA256:
`899e99afb8366df593aaeb344650448fa703a90f56d06ec41cbfb9f009b933e0`.
Raw proofs, publications, weights, inputs and executable stay in the internal
step421711 evidence archive, alongside original commands/logs, source/tree,
fixture pins and checksums. Only aggregate results and reproduction code are
committed. See REPRODUCE.md and results/ for public summaries.

Draft development had a dictionary type mismatch and a delimiter error; both
were fixed before the frozen-source run. The final-census runner's JSON filename
collided with its measurement export; the complete export was recovered from
its retained JSON log line into `final-proof-metadata.json`, without rerunning a
proof. No failure from these draft steps is reported as a passing final test.

## Directory check and remaining scope

Checked Gist v1.6 revision `652088e0d25cb87623e2688a5bf69d307acbcc7f`, workspace,
directory inventory and development guide at start and submission. Core owns only
exact Commitment transport; Engine owns generic manifest metadata; Graph owns
its versioned envelope; Model owns the v39 outer entry. Measurement code is in
private research test modules/Research. Standard Rust modules and one-way
Models→Engine→Graph→Core dependencies remain; no Node interface or scheduling
change. Inventory and architecture/development notes are updated. No Gist norm
change was needed, so its history was left untouched.

No new T64/cap30/security-parameter benchmark, statistical repeatability study,
protocol optimization or cryptographic binding review was performed. Earlier
human Review remains independent and unresolved. The proof file format changes;
users must select the appropriate reader or the explicit research conversion.

Resource handling: manager lease `zkie-step421711-20261230` covered all remote work. After the report push and clean-checkout synchronization, release confirmation is reported in the delivery message. No other job was controlled by this task.
