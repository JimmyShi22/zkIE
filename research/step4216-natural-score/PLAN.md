# Natural Score contract and joint Softmax range work

Baseline: 4bc5b3f3a8f2979a64ca3a9727b9baaf36af2bb7.
Status: final executable source passed real T64/T512 Model, saved-proof replay and Workspace regression; report-only delivery follows.

1. Establish integer bounds for signed29 Q/K, the native row C representation,
   bounded tail decomposition and the joint rounded/clipped relation.
2. Implement only checked relations in Core, compose native row and tensor
   bindings in Graph, and freeze model contract/identity changes in Models.
   Preserve every old active output; document changed masked sentinels separately.
3. Authenticate the actual EXP table prefix and endpoint condition, without
   treating zero-filled PCS padding as valid table rows. Reuse constrained bits
   where the existing interface permits it; record retained commitments.
4. Run local boundary/configuration and relationship tests. Freeze source before
   final real L60/T64 and L500/T512 Model execution, saved-proof independent
   replay, integer-reference/negative tests and Workspace regression.
5. Report per-range timing, Score/Softmax net cost, PCS, memory, identities,
   source/evidence hashes and any unverified scope. Recheck directory placement,
   normally fast-forward the existing PR branch, then release resources.

Architecture precheck: existing workspace and directory inventory reviewed.
Core owns reusable relations; Graph owns operator/data binding; Models own
instance contracts; Engine remains generic. Existing research and proofs stay
unchanged. The candidate removes the redundant Score/Delta/Index checks only after binding the replacement relations; final acceptance is documented in REPORT.md.
