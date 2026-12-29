# PCS execution changes and review boundaries

## Bound evaluation receipts

The old boundary absorbed an opaque WHIR proof before the next local challenge,
or when a relation serialized a proof into another context. The relation API only
uses its returned evaluation; WHIR internals are opaque. The new explicit receipt
binds the full expected opening statement: version, backend configuration,
canonical physical root/layout, local table/point, value and origin fingerprint
plus local ordinal. Required roots have already been bound before points were
sampled. The receipt is absorbed at the same local barrier, before any subsequent
append/challenge. Serialized subproofs carry this same receipt. This is a
versioned transcript change, not deletion of the former flush boundary.

Verifier constructs the receipt from its own root, point and expected value and
compares the exact bytes. Every receipt is also registered in the request ledger.
The final batch binds the complete canonical ledger and verifies every root's
native prescribed-point requests. Model acceptance occurs only after all batches
and all local relations succeed. A receipt alone never authenticates a value.
No batch can be omitted, replaced, or introduced solely by the Prover. Conflicting
same-root/table/point values reject. Cross-request bindings remain distinct.

Why delay is applicable here: local arithmetic protocols consume evaluations and
transcript challenges, not WHIR proof internals. Values, roots, points, layout and
all local protocol messages are bound before those challenges. The backend opening
is an authentication obligation for those statements, discharged before Model
acceptance. No witness depending on a later challenge is committed earlier, and
no commitment is moved after a dependent challenge. Old wire/transcript bytes are
not claimed compatible. Test the changed challenge chain, all receipt fields,
missing final batches, subproof serialization, and end-to-end replay.

## Memory

The previous session retained ProverData even after a serialization barrier
materialized and withdrew its terminal ticket. The receipt path removes cancellation entirely, so this historical retention
is reported as an old-path cause, not a new-path memory saving. Evaluation folding now
allocates half a table, not a full copy, without changing arithmetic.
The new receipt strategy may retain additional roots until finalization; measure
this explicitly rather than claim a memory gain. Consuming native opening can
move ProverData only when no witness or registry owner remains.

## Grouping

max_stacked_variables is an explicit validated instance execution policy.
A native table larger than the grouping cap remains alone; never truncate a
tensor or weaken backend parameters. The physical policy is bound to model/DAG
identity, unlike worker thread count. Local measurements compare identical
workload, actual stacked domain and parameter diagnostics. No global round or
single-root requirement is introduced.

## Not assumed solved

Synchronous legacy commit calls return a root immediately. Data not registered
before that deadline cannot retroactively join that root. Compile-time logical
source coverage and cross-call ready registration must be measured separately
from terminal opening aggregation; equal bytes are not logical identity.
Committed merges carrying relation/challenge obligations remain unless an
independent replacement is implemented and tested. Virtual merges always retain
their producer obligations. This document is implementation reasoning, not a
production security audit or claim that target bits equal system security.
