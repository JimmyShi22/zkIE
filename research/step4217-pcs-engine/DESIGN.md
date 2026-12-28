# PCS Engine integration

The numerical model is unchanged. Core uses existing p3-whir 0.7.0
MultilinearPcs commit/open_at/verify_at; no PCS algorithm is substituted.
Engine owns grouping and verifier-owned expected requests. A root's table/column
mapping is immutable; individual source dimensions remain native.

## Transcript boundaries

Opening events are queued through existing contexts. A subsequent append or
challenge forces the original operation first. Dropping a terminal context
registers its final obligations; the request rejects live contexts, omitted or
extra groups, conflicts and failed finalization. Batch binding includes the
request, physical root/parameters/layout and canonical source ledger. The source
ledger is retained even when identical same-table/point/value evaluations use one
physical request. Independent roots still require independent native proofs.

## Identity and ownership

PolynomialRegistry accepts opaque canonical source IDs and frozen representations,
checks identical-ID content/representation conflicts, seals only ready IDs and
releases input buffers after committing. It does not hash data to invent an ID.
The production Range virtual-input path supplies its existing source binding;
committed-input Range bindings can cover multiple roots and are not reusable IDs.
Static handles preserve existing approved publication and cached data. Migrating
all old call sites to compile-time Graph IDs remains a limitation, not a completed
claim. Engine register metadata locks do not enclose Merkle or opening work.

Pending Core contexts capture the request handle through a scoped injection.
The scope is thread-local and non-Send; explicit registry registration is
thread-safe. No new operator concurrency is enabled. New worker threads must
explicitly enter their request scope; implicit thread-local propagation is not
claimed. Existing PCS work reuses the configured pool.

## Compatibility

Model definition v17 and Block proof v30 bind this encoding/physical-layout change.
Numerical formulas, tables, rounding, masks and accepted bucket rules are unchanged.
Prior serialized commitments/proofs require their archived verifier. No compatibility
claim is made for old wire bytes under this new verifier. Virtual Claim Merge
remains unchanged where it carries upstream or transcript obligations.

## Scope and metrics

Report committed roots separately from logical tables, deferred source claims,
unique physical requests, native batch calls and immediate barrier calls.
Operator timings exclude terminal work moved into pcs_batch_prove/verify;
these batch times are reported separately and never added to inclusive totals.
Arc cloning is not a Tensor copy. Instrument actual ProverData clone calls and
local evaluation buffer copies; the backend's stacking-buffer allocation remains
an additional cost. Request-lifetime memory can rise even when proof size falls.


A proof message serialized before Engine finalization is also a binding barrier,
including a message passed into another relation context. Its original opening
is materialized in the saved local transcript, removed from terminal batching,
and the verifier replays that inline event. The regression compares its bytes
and the next relation's challenge with the immediate path. This closes the gap
between local Context termination and actual last use of its proof message.
