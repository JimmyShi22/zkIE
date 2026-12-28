# Softmax joint chunked Lookup investigation

Baseline: `14ab7e9907934740713daf51fcb698eacfac7cee`.
Decision: retain the existing production relation. The independently
implemented packed-query candidates tested here are incomplete and have no
demonstrated net benefit. This does not establish that every possible joint
Lookup design is slower.

The study used real frozen T64/L60 and T512/L500 Score tensors and the
baseline EXP table, with the original Q51/Q14/Q15 configuration. The
inference-only input generator recomputed C and confirmed all 49,152 / 3,145,728
probabilities against the frozen integer references, including padding.
It generated the remainder and low-tail chunk inputs, not a proof of them.
Selected integer boundary and non-wrap calculations are in MATHEMATICS.md and
boundary_cases.py; source/target row and transcript binding still require
proof, not just sampled arithmetic.

## Component measurements

A single packed query contains one EXP lane, five remainder/low-tail lanes,
and two padding lanes; its domain is eight times the padded source domain.
The EXP and chunk ranges use one concatenated *physical* table in this
experiment, with independent tagged table segments. This is an experimental
cost probe and does not authenticate its full meaning.

| Bucket | Layout R / tail | Query domain | Table entries / domain | Table commit (s) | Query commit (s) | Lookup prove (s) | Partial reconstruction (s) | Conservative class binding (s) | Lookup / reconstruction / class bytes | Process peak KiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T64 | 13+12+12 / 13+12 | 524,288 | 208,897 / 262,144 | .026078 | .099457 | .833528 | .500291 | .993854 | 249,560 / 440,612 / 627,003 | 216,372 |
| T64 | 16+16+5 / 16+9 | 524,288 | 262,689 / 524,288 | .051138 | .097831 | 1.152145 | .511587 | .982756 | 259,152 / 442,852 / 625,595 | 246,140 |
| T512 | 13+12+12 / 13+12 | 33,554,432 | 208,897 / 262,144 | .026064 | 7.090456 | 36.697097 | 41.291912 | 75.106796 | 314,220 / 727,629 / 1,675,315 | 6,362,568 |
| T512 | 16+16+5 / 16+9 | 33,554,432 | 262,689 / 524,288 | .049502 | 7.141311 | 36.484202 | 41.249166 | 75.307093 | 324,132 / 731,149 / 1,671,475 | 6,396,948 |

Measurements are single runs, Release, CPU 0–15, PCS 16 threads, other work
serial and research WHIR 32/10. Table commitment is a separate static setup;
the next four timings are sequential and include the partial relation work
specified in MATHEMATICS.md. The individual serialized objects include their
own roots and are not a complete combined proof size. See components.csv for
actual C/O/Range/Merge counters and precise timings. The earlier unbound
Lookup-only and reconstruction-only probe logs are retained internally.

For the 13+12+12 design, query commitment + Lookup + partial reconstruction +
conservative class binding costs 2.427 s at T64 and 160.186 s at T512, before
the missing obligations. The baseline complete EXP Lookup scope measured
2.259 s and 131.764 s respectively. The scopes are not equivalent: the probe
still lacks valid-prefix, endpoint/rounding, score/C and high-tail bindings,
and its conservative class range is not a proven minimum. Therefore the
numbers justify retaining the existing implementation for this candidate;
they do not prove a lower bound for an improved typed or batched protocol.

For T512 13+12+12 the instrumented Lookup used 3 dynamic commitments /
8 openings; partial reconstruction used 7 / 17; class binding used 22 / 39
and one Range proof. Query setup has two additional commitments and table
setup one static commitment. Timings are nested inside their respective
component, and are not added again. These are probe counts, not changes to the
production Model.

## Reproduction

See REFERENCES.md for the pinned public reference and provenance. Build the
research-only example using `cargo build --release --locked --offline -p
zkie-core --features research-test-hooks --example
step4216_joint_chunk_lookup`. Run make_real_inputs.py with the preserved
Score, probability and EXP files and token/length values, then set
`JOINT_INPUT_DIR`, `JOINT_EXP_TABLE`, `JOINT_LAYOUT` and run the example
on CPU 0–15. Its output explicitly says `binding=INCOMPLETE`. The negative
component checks reject a wrong projection lane and a wrong reconstruction
constant; they are not a substitute for the missing end-to-end constraints.
The proof-system component uses the repository code, not DeepProve code.

The original model implementation, signed29 ranges, natural Score bound,
virtual claims, tagged EXP prefix/endpoint, mask, padding and all security
parameters remain unchanged. This round neither modifies GELU/LayerNorm nor
adds a new proof format. See the final acceptance record below for the tested
source, two real Model runs, independent saved-proof replays and limitations.

## Final Model acceptance

Final executable source: `ae0a8e038e40ec5cf8e8d5dc5070822be88730c3`,
tree `ee13266ab25376711f27babffa1ff1165e08d131`. The later delivery
commit changes report/plan/checksum documents only. Both runs use the real
Block 0 model, frozen inputs/weights, Release, CPU 0–15, 16 PCS threads and
otherwise serial execution, 32-bit research security / 10-bit PoW. The
production path is unchanged; these are repeated single-run observations,
not measured benefits of the incomplete candidate.

| Metric | T64 baseline | T64 final | T512 baseline | T512 final |
|---|---:|---:|---:|---:|
| Commit (s) | 1.159815 | 1.159752 | 1.263494 | 1.263446 |
| Inference (s) | 2.373588 | 2.215974 | 17.446669 | 17.562077 |
| Prove (s) | 21.272442 | 21.293404 | 265.031233 | 265.120913 |
| Verify (s) | .849596 | .849873 | 2.191218 | 2.190923 |
| Softmax Prove (s, inclusive) | 2.333891 | 2.335516 | 133.559644 | 133.553930 |
| EXP Lookup Prove (s, inclusive) | 2.259405 | 2.261362 | 131.764227 | 131.757078 |
| Score Prove (s, inclusive) | 3.856756 | 3.856230 | 25.620285 | 25.621406 |
| Dynamic PCS commitments | 353 | 353 | 634 | 634 |
| PCS openings | 603 | 603 | 882 | 882 |
| Range proofs | 92 | 92 | 92 | 92 |
| Claim merges | 302 | 302 | 583 | 583 |
| Proof bytes | 10,327,560 | 10,327,560 | 25,042,207 | 25,042,207 |
| Normal peak KiB | 1,054,156 | 1,072,952 | 10,218,368 | 10,268,136 |

Static commitments remain 34 / 32. The entire test process including
negative controls peaked at 2,264,768 / 10,268,136 KiB. The following
range scopes are nested within the EXP Lookup scope and must not be added to
its total:

| Range scope | T64 baseline → final (s) | T512 baseline → final (s) |
|---|---:|---:|
| Remainder | .825978 → .829564 | 59.327231 → 59.232473 |
| Tail low | .543014 → .544163 | 39.763087 → 39.819168 |
| Tail high | .055032 → .054627 | 3.601903 → 3.611596 |
| Tail gap | .053811 → .054169 | 3.612240 → 3.619748 |

Complete Commit → Inference → Prove → Verify and a separate process verifying
the saved proof passed for both buckets. Final outputs and recorded
intermediates matched the frozen integer reference, including padding:
49,152 / 393,216 final integers. Both runs reported 41 proof mutation
controls and rejected wrong length/output/padding/cross-context, rounding
configuration, table clipping and PCS parameter changes. The baseline and
final model DAG and publication identities are unchanged. No new
production proof encoding is introduced.

The final `cargo test --workspace --all-features --release --locked --offline`
executed 111 suites: 341 passed, 0 failed, 53 explicitly ignored; the real
Model and saved-proof tests above were run separately. `cargo fmt --all --
--check` passed. Existing warnings, including one harmless research-example
parentheses warning, remain; ignored historical long tests were not run.

Evidence, fixture pins, saved proof/public input/output and replay files are
retained internally. The checksum manifest SHA-256 is
`9423ded7544bd07324593d845927735c3ab7cc63bba735777c0a334b8dca3ac4`;
individual proof and Workspace log hashes are in artifact-hashes.json. To
replay within the authorized environment, restore the fixture paths referenced
by the recorded environment file and run `replay-final64.sh` or
`replay-final512.sh`; each uses the saved test verifier executable and the
saved proof/publication. Large proofs and original tensor files are not
added to Git.

Architecture checks at start and before delivery used the existing v1.5
Gist, workspace, directory inventory and development guide. The only Core
manifest addition is a research-feature-gated example; the experiment is
under Research and is not exported from a production module. Directory
inventory and workspace documentation were updated. The previous human
Review item remains open; this research does not decide it.
