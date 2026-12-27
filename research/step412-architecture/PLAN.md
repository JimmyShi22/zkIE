# Step 4.1.2 architecture plan and baseline audit

Status: implementation source validated; exact report-tree results are in the delivery handoff. Baseline: fd4a0ef6fa3f64f8085a2f77943686feae36983c.
Do not treat this plan as acceptance; preserve proof encodings, transcript labels,
existing checks, research evidence and the validated fixed model configuration.

## Dependency order and acceptance

1. Audit actual responsibilities and dependencies; record proposed boundaries.
2. Extract reusable protocol implementation with graph-owned opening adapters;
   preserve each deployed domain label, dimension, serialization and call order.
3. Clarify graph relations versus engine dispatch and migrate model-owned generic
   logic when the existing semantics can be preserved. Replace shared-scope
   inclusion only where explicit module interfaces preserve behavior.
4. Run standalone Core checks, complete workspace tests, full model four phases,
   saved-proof verification in a separate process, negative and claim coverage.
5. Compare same-configuration benchmark to the Step 4.1.1 baseline; record source
   tree, commands, logs, proof hash, environment, time and memory. Verify old proof
   and ProofDAGId; any incompatible encoding needs an explicit version and review.
6. Commit verified source normally on the baseline and update the existing PR.

## Baseline responsibility audit

| Module or group | Actual baseline responsibility | Target / caution |
|---|---|---|
| core: field, PCS, transcript, sumcheck, mul and product reductions | Generic arithmetic and WHIR components; no workspace crate dependency | Remain independently usable |
| core: protocols/logup_indexed | Indexed lookup protocol with an opening boundary | Preserve as model for other adapters |
| graph: relations/linear_relation, linear512 | Same affine protocol; 8/9 variables and distinct transcript domains | Share core implementation; keep Graph opening boundary and both legacy versions |
| graph: relations/product_relation, product512 | Same product protocol; 8/9 variables and distinct transcript domains | Share core implementation without changing opening role or bytes |
| graph: relations/range8 | Range decomposition, Boolean products, opening management and bounds | Separate reusable protocol from Graph-specific bounds and opening management |
| graph: relations/dot_relation, link512 | Product sumcheck / vector-link proof coupled to Graph openings | Evaluate reusable mathematical protocol separately from authenticated bindings |
| graph: claim_merge | Multipoint sumcheck plus Graph Claim and Slot identity | Core reduction is reusable; graph owns claim and slot binding |
| graph: relations/rne512, rounded_division, integer_sqrt | Integer witnesses and compositions of range, affine and product proofs | Integer/operator semantics stay in Graph; extract only independent protocol parts |
| graph: relations/maximum, pair_max, normalize | Operator-specific witness, ranges and affine/product composition | Remain Graph relations |
| graph: relations/exp_q8, exp_tail, gelu_q8, rescale_exp | Fixed operator-specific lookup semantics and proof composition | Remain Graph, reuse protocol adapters |
| graph: relations/maximum_exp, softmax_proof | Composite operator semantics | Remain Graph composition |
| graph: composable/state, execution, plan | Relation/claim state, graph plan and execution adapters intermixed | Preserve graph semantics; put generic driving and resource ownership in Engine |
| graph: composable operator/data includes | Shared lexical scope exposes internals; proofs and serialization depend on shared types | Introduce explicit Rust module boundaries without changing encoded objects |
| graph: builder, numeric contracts and bounds | Operator composition, static config and bound propagation | Stay Graph; grow reusable builder rather than model-specific Engine code |
| engine: model, serial, integer_context, witness, benchmark, storage | Model API, serial dispatch, request context, measurement and mapped storage | Keep model-agnostic scheduling and lifecycle |
| models: gpt2-block, poc-arithmetic | Model configurations and graph composition through common Model | Keep model-specific shape and parameters here |
| models: poc-attention, poc-two-query, poc-linear-lookup | Model graph plus older operator-level proving and opening-based audit | Migrate to shared Graph interfaces where semantics and acceptance remain intact |
| models: poc-mul and research/legacy-models | Compatibility entry points and historical native/Hint experiments | Retain reproducible history; migrate formal examples to owning crate |

Baseline measurement: 3 tokens, hidden 4, 2 heads, MLP 16, Q8, 256
lanes, experimental 32-bit security; Proof 63,471,114 bytes, Prove 399.275 s,
Verify 47.714 s, peak RSS 592,280 KiB. These are single runs, not statistical
performance guarantees. Earlier failure and subsequent passing logs remain in
`research/step411-refactor`.

## Stage status

| Step 4.1.2 stage | Deliverable | Status |
| --- | --- | --- |
| a: responsibility audit | Core/Graph/Engine/Models and each relation family audited | Complete |
| b: reusable Core protocols | Affine, range/Boolean, product, dot, vector projection and multipoint; legacy domains retained | Implemented; fixed WHIR/Goldilocks versions remain |
| c: Graph | Operator/data modules, Graph-owned binding and claim routing | Implemented; plan/state/serialization retain shared scope |
| d: Engine and models | Generic scheduler, timing and integer Model benchmark; model-owned tests/examples | Implemented; older POC orchestration remains |
| e: regression | Full workspace, block proof, independent-process verification and same-scope comparison | See `research/step412-architecture/RESULTS.md` and final handoff |
| f: delivery | Normal fast-forward to the existing review branch; no merge | Awaiting Review after push |
