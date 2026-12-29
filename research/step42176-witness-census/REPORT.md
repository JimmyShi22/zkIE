# Step 4.2.17.6 — Witness census and serialization redundancy

Status: research measurements and offline simulations only. No production
optimization, changed decoder/default/protocol, replacement proof, or binding
assessment. The outstanding human binding Review is unchanged. PR #56 remains Draft.

Baseline: `de6831c846714404f6240f44c86540e8917ad1c6`; existing v34 production
`8f2d77d0c86469d94bb2a10aeab58bac6f3c52ef`.
Research source snapshot: `d016c65ab73966d718637dcd8765621bad705efc`, tree
`afe6d0946e32f5762338b767a794b4e2336dd097`. Tests ran from the baseline checkout
with test instrumentation; the eight Rust/Cargo files were subsequently checked
byte-for-byte against the preserved tested worktree and this frozen commit.
Later delivery changes are report/inventory only. See [source provenance](results/source-provenance.json).

## What was actually run

Reused the two saved v34 L500/T512 proofs and existing fixture pins. The current
Model and Graph decoders read and reserialized those exact files identically.
No full proof or independent verifier replay was rerun; previous replay results
remain in the [v34 report](../step42175-opening-receipts/V34-REPORT.md).

For missing content statistics, the real `Gpt2Block::commit`/`inference` entry
ran with archived weights, 90/17, cap26, PCS64, CPU0–63, Release. Static commitment
was performed once; the research observer intercepted the existing forward
registration calls, with no dynamic commitment, opening or Prove. The baseline
integer output matched the archived reference. All 626 logical source/part/domain
entries matched the saved cap26 proof manifest exactly. The same L500 input was
repeated, then two windows of the real capture were run: L499 after dropping the
first token, and the L488 prefix. These are different real-input sequences, not
independently captured prompts. All use T512; no new T64 sample was required.

The current model precision remains LN1 Q12/16-bit input, LN2 Q12/19-bit input
with Q51→Q12 shared rescale; Score Q51, EXP grid Q14/P Q15, V Q24, GELU grid
Q12/output Q14, final Q26→Q12 rescale. Range-bit fields and multiplicities are
integer encodings, not tensors carrying these model fractional precisions.

## Dynamic witness inventory — measured

| Collection component | Polynomials | Native field elements | Share |
|---|---:|---:|---:|
| Attention×V | 14 | 14,680,064 | 2.172% |
| LN1 | 105 | 37,149,696 | 5.496% |
| Final output rescale | 28 | 28,311,552 | 4.188% |
| LN2 and shared input rescale | 157 | 62,728,192 | 9.280% |
| GELU | 186 | 177,831,936 | 26.308% |
| Score/Softmax collection | 136 | 355,254,272 | 52.556% |
| **Total** | **626** | **675,955,712** | **100%** |

Canonical 8-byte field storage is **5,407,645,696 B = 5.0363 GiB**. This is
payload size, not peak prover RSS, allocation traffic or total live witness
memory. There were 133 registration calls, 626 unique logical IDs/parts, and
**zero repeated registrations of the same ID** in each sampled pass. This does
not measure every earlier Compute allocation or prove that generation is unique.

| Witness kind | Polynomials | Elements |
|---|---:|---:|
| Range/bit tensors | 510 | 612,745,216 |
| Generic graph relation integer columns | 66 | 4,733,952 |
| LN row A/B auxiliaries | 4 | 2,048 |
| Standalone rescale remainder columns | 4 | 917,504 |
| Softmax joint lookup/endpoint columns | 17 | 46,186,496 |
| GELU relation columns | 21 | 11,010,048 |
| Lookup multiplicities | 4 | 360,448 |

Range/bit tensors are **90.649%** of native elements. Multiplicity domains remain
native to tables: three GELU columns total 98,304 elements and one EXP column
262,144. A/B each use 512 native elements. The static publication's 32 logical
polynomials are outside the 626 dynamic count and were not content-deduplicated.

All **77 × 2^22** columns originate in the Softmax joint path: 37 remainder bit
planes, 25 tail-low planes, four planes for two 2-bit ranges, seven joint columns,
three endpoint columns and one EXP output column. The **302 × 2^20** columns are
all range/bit tensors: Attention×V 14, LN1 30, final rescale 26, LN2/shared rescale
48, GELU 156, Q/K operand ranges 28. See [large columns](results/large-polynomials.csv).

[Per-column data](results/witness-columns.csv) includes the actual logical owner
hash/part, collection component, source/parent tags, native MLE size, exact
content equality links, and prepared range minimum/width/input domain when
available. These protocol-local columns do not all have an individual Graph
DataNode. The registry does not supply a complete friendly Node/Relation name or
fractional-precision annotation for every private graph slot. We retain exact
identities and roles, rather than inventing those labels or assigning model Q
precision to bit/carry columns. This is a remaining attribution limitation.

## Content equality and storage simulations

Whole-column and 4,096-element chunk equality were checked using canonical field
values after hashing; equality is not inferred solely from a digest. No raw
witness arrays were written or published.

| Sample | Zero / one / other constant columns | Whole duplicate columns | Whole unique elements | Unique 4096-chunk elements | Columns equal to original at same ordinal |
|---|---:|---:|---:|---:|---:|
| Original L500 | 53 / 1 / 2 | 122 | 567,592,448 | 395,642,368 | — |
| Repeated L500 | 53 / 1 / 2 | 122 | 567,592,448 | 395,642,368 | 626 |
| Window L499 | 55 / 1 / 2 | 126 | 564,444,672 | 395,730,432 | 63 |
| Prefix L488 | 53 / 1 / 2 | 122 | 567,592,448 | 385,377,792 | 78 |

Original all-zero columns contain 36,250,624 elements; the all-one column 8,192;
the other two constants 512 each. The latter match the frozen LN target constant
in `config/precision.rs` and the scale relation's public target numerator. This
is a configuration-defined candidate, unlike zero bits observed only on samples.
It does not authorize removing the corresponding protocol-local representation.

Whole-content shared backing would save **108,363,264 field slots / 866,906,112 B
(16.03%)** before indexing/ownership overhead. Chunk-level dictionary storage
would save **280,313,344 slots / 2,242,506,752 B (41.47%)** before its references,
hash map and materialization overhead. These alternatives overlap: do not add
the savings. Neither implies an equal reduction in peak RSS.

| Scenario | cap26 physical groups / elements / padding | cap30 physical groups / elements / padding |
|---|---|---|
| Saved actual logical inputs | 11 / 679,477,248 / 3,521,536 | 1 / 1,073,741,824 / 397,786,112 |
| Memory sharing only | **unchanged** | **unchanged** |
| Hypothetical content-ID collapse (not implemented or validated) | capacity packing 9 / 570,425,344 / 2,832,896 | capacity packing 1 / 1,073,741,824 / 506,149,376 |

The last line is an optimistic capacity-only bin simulation of 504 content-unique
columns; it is **not** an actual commitment/opening count or an allowed identity
mapping. Static scope stays separate. Actual dynamic C/O remain 11/11 and 1/1,
with static 1/1. Chunk storage simulation does not define new polynomial domains
and therefore has no claimed PCS group count. Sharing read-only buffers while
retaining every logical identity may be ordinary engineering; collapsing PCS
identities or turning sampled constants into public/static inputs requires
separate design and human Review. No such change was made.

## Wire bytes — exact, non-overlapping accounting

Both saved file hashes and round-trip bytes were checked. All **628** occurrences
of known dynamic Commitment Views have typed field paths: Model fields plus
nested Graph objects. There are 510 inside Range objects and 118 elsewhere.
[Full paths](results/wire-typed-paths.csv), [top fields](results/wire-top-fields.csv)
and [disjoint byte ledger](results/wire-disjoint-fields.csv) are supplied.

| Category | cap26/17 | cap30/28 |
|---|---:|---:|
| PCS Batch | 1,740,592 | 304,345 |
| Opening Marker | 3,464 | 3,464 |
| Sumcheck | 829,728 | 829,728 |
| GKR | 44,656 | 44,656 |
| Range: raw roots | 36,720 | 36,720 |
| Range: Option tags + table indices | 4,590 | 4,590 |
| Range: Shape vectors | 689,808 | 5,112,240 |
| Range: remaining fields | 18,528 | 18,528 |
| Other: raw roots | 8,496 | 8,496 |
| Other: Option tags + table indices | 1,062 | 1,062 |
| Other: Shape vectors | 248,112 | 1,182,832 |
| Other: Manifest | 232,359 | 230,179 |
| Other: remaining fields | 9,879 | 9,879 |
| **Total file bytes** | **3,867,994** | **7,786,719** |

Range totals remain exactly **749,646 / 5,172,078**; Other totals exactly
**499,908 / 1,432,448**. Nested Sumcheck/GKR are not counted twice. The 18,528 and
9,879 residual bytes are retained as residual fields, not claimed eliminated.

The cap30 View carries the complete 626-shape list: `8 + 626×16 = 10,024 B`.
Its current encoding is 72 B raw root, 1 B Option tag, 10,024 B shapes and 8 B
table index = **10,105 B per View**. There is no 32-byte-root assumption. Thus
Range's **4,422,432 B** increase is entirely Shape-vector growth. Other's Shape
vectors grow **934,720 B**, offset by a **2,180 B** smaller Manifest. Relation
counts, non-layout Range bytes, Sumcheck and GKR sizes did not grow.

Manifest breakdown is in [manifest fields](results/manifest-fields.csv). Of its
cap30 230,179 B, frozen representations use 123,533, owner strings 45,072,
request namespaces 25,040, logical slots 18,780, root/layout 10,097, variables
5,008, parts 2,504, and headers/event/backend 145. There are 237 distinct frozen
representation encodings, one request-namespace encoding and one logical-slot
encoding. They have different semantic roles; byte equality does not merge them.

## Offline wire storage estimates — not a new proof format

For Shape vectors only, store each distinct encoded list once with an 8-byte
dictionary header, an 8-byte length per dictionary entry and a 4-byte reference
per occurrence. This covers typed Views and the Manifest's own Root.shapes, with
non-overlapping intervals checked against the original bytes.

| Quantity | cap26 | cap30 |
|---|---:|---:|
| Shape occurrences / distinct lists | 639 / 5 | 629 / 1 |
| Measured Shape bytes | 948,024 | 6,305,096 |
| Dictionary + references (estimate) | 8,820 | 12,556 |
| Estimated byte saving | 939,204 | 6,292,540 |
| **Estimated total after layout-only representation change** | **2,928,790** | **1,494,179** |

The cap30 estimate differs from the suggested ~2.43 MB because this census
counts all 628 typed View lists plus the manifest list. It is a representation
budget, not a measured compressed file, performance result, decoder proposal or
security-equivalence conclusion. No alternate proof bytes were produced.

Separately, Manifest-only dictionaries estimate: frozen representations
123,533→52,691 B; request namespaces 25,040→2,560; logical slots 18,780→2,550.
A one-entry backend dictionary in cap30 would **increase** 44→64 B; cap26's
11 copies would fall 484→104. These estimates include their own headers and
references, and are not folded into the layout-only table. Repeated raw roots
are only 45,216 B across all views, much smaller than layouts. No need to infer
that the commitment hash or verification work itself became large.

Any later format work needs an explicit version/entry contract, bounds-checked
references, preservation of ordering and every logical source/layout/value/
configuration field, and independent compatibility tests. It must not equate
content equality with identity or omit information currently used by verification.
Those are requirements for future work, not a completed binding Review here.

## Recommendations and limits

| Priority | Candidate | Measured basis | Complexity / status |
|---|---|---|---|
| 1 | Shared immutable layout storage in memory | 628 View copies; cap30 list 10,024 B | ordinary ownership engineering candidate; allocation/CPU benefit not benchmarked |
| 2 | Versioned layout references on wire | cap30 6.29 MB offline layout saving | format change; needs compatibility and human review of retained information; not implemented |
| 3 | Reuse generated backing storage without changing logical identities | 122 equal columns, 0 duplicate ID registrations | memory-only candidate; source-aware lifetime/copy profiling needed; actual PCS inputs unchanged |
| 4 | Manifest representation dictionary | 237 frozen encodings in 626 members | modest byte saving, additional format complexity; separate from layout estimate |
| 5 | Chunk storage / public or static candidates / PCS identity collapse | chunk equality and two configuration-constant columns | storage costs and protocol implications differ; no staticization conclusion from samples; further research/human Review |

The census is not a measurement of all allocation/copy traffic, ProverData clones,
or exact peak-RSS savings. It does not test independent prompt diversity, decode
every private graph slot into a friendly name/Q annotation, measure a new format,
or establish that any proposed identity change is valid. The preserved human
binding Review remains open. No full Workspace regression or full model proof
was repeated for this instrumentation-only task; previous v34 proof/replay
measurements are historical evidence, not new acceptance results.

## Tests, provenance and directory review

- Real L500 reference/manifest census, repeat and two windows: completed.
- Saved Model and nested Graph byte round-trips: completed on both archives.
- Current Model unit tests: **15 passed, 0 failed, 5 ignored** (fixture tests remain explicit).
- Graph wire-version tests: **3 passed, 0 failed**.
- Python accounting tests: **4 passed**; exact category/field totals and typed View coverage asserted.
- Default Release `cargo check -p zkie-gpt2-124m-block`, research test builds, fmt and diff check: passed.
- The metadata parser originally used a 23-byte tag instead of 24; fixed and unit-tested. Only the original sample's missing metadata was recaptured; repeat/window content results were retained.
- The first launch found no `/usr/bin/time`; no computation started. Python resource accounting was used. A fixed-root-length assumption in the offline script was corrected to actual encoded length. Graph's JSON dependency was added only under dev-dependencies. Error logs remain internal.
- Base-only recapture elapsed 30.916 s, census-process HWM 7,627,676 KiB. This includes observer memory and is not a new prover measurement. Initial multi-sample results are retained as JSON; its initial log was superseded by the base-only rerun, so no raw first-run timing log is claimed.

Production diffs are only `cfg(all(test, feature="research-test-hooks"))` module
declarations and a Graph dev-dependency/lock entry. No new public API, Node
interface, regular decoder or default changes. Rust child modules follow their
physical Model/Graph directories; offline tooling/report/aggregates are in
Research. Workspace architecture, development guide and directory inventory
were checked before work and before submission. Gist v1.6 revision
`652088e0d25cb87623e2688a5bf69d307acbcc7f` was read; no norm changed, so the Gist
was not edited.

Internal evidence collection: `zkie-step42176-evidence`, with saved metadata,
Graph extracts, logs and `EVIDENCE.sha256`. Public [manifest](results/EVIDENCE.sha256)
SHA256: `c72c8dd332cc89fc2ee7446158920d9a9ce6b6ea1d1e1cd5687fdb9e8e6e3aef`.
Old proof/fixture archives were not altered. Only aggregate tables and code are
in Git. [Reproduction commands](README.md) use those retained archives.

Manager lease `zkie-step42176-census-20261229`: granted 2026-12-29 17:32:53
UTC+8, **RELEASED confirmed by manager** after 1h34m37s. Manager verified no task
jobs remained and preserved evidence/checkpoint. Execution checkout was clean at
`d016c65a`; final report commits are Mac-side only. No new remote computation is
scheduled. Delivery remains on the original Draft PR #56, awaiting Jimmy Review.
