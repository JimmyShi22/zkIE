# Natural Score and Softmax range work

Status: implementation candidate; final-source T64/T512 full proofs, replay,
Workspace regression, measurements and delivery remain pending. Baseline:
4bc5b3f3a8f2979a64ca3a9727b9baaf36af2bb7. Prior proofs and evidence are retained.

The candidate derives the Score interval from authenticated Q/K signed29
ranges and the checked 64-term MatMul. It removes the separate Score range
proofs while retaining the operand proofs and the virtual Score claim. The
configured C interval, public mask sentinel, wide clipped-rescale, endpoint
tag, existing remainder bit and table prefix are bound to the new graph and
proof versions. The final public Q12 output remains the same integer model;
the masked Score sentinel intentionally changes. See MATHEMATICS.md for the
conditional lifting arguments, field and host bounds, and composition duties.

Local checks completed during development: native row and row-to-tensor
bounds; endpoint remainder bit binding; wide source-claim and heterogeneous
Lookup composition; changed request, table, axis, precision, flag and remainder
negative checks; signed29 MatMul and mask endpoints; Q10/Q12/Q14 component
roundtrips; a real T16 Block roundtrip; and a 60-token inference/output check
on an intermediate source. The initial Q10 component run found an oversized
historical test table domain; the fixture dimension was derived from the real
table length and the three-precision retry passed. Logs distinguish the
intermediate source from final acceptance. Earlier untagged component timings
are not a like-for-like comparison of the final candidate.

The original untagged Lookup retains its caller-owned index and padding
obligations. The new tagged path uses independent transcript challenges for
the valid-row and endpoint markers and a verifier-owned prefix. The endpoint
relation reuses the previously constrained remainder bit. Verification returns
its Score claim only after a backend- and request-bound Lookup receipt; the
Graph must then close it against the public mask and upstream MatMul.

Directory precheck: v1.5 Gist, workspace and directory inventory reviewed.
Core owns generic math/Lookup/range relations, Graph owns Softmax composition,
Models own configured bounds, Engine remains unchanged. Research programs and
historical candidate checkpoints are separate from the formal Model entry.

Final result table, actual per-range/PCS data, proof identity and replay hashes,
resource release and limitations will be added only after real execution.
