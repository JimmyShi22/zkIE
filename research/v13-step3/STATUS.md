# Step 3 v1.3: candidate for review

| Phase | Scope | Status |
| --- | --- | --- |
| I.1 | Core / Graph / Engine | Reused; compute and committed-proof directions separated |
| I.2 | Mul and AddMul | Restricted integer Models, request binding and tests complete |
| I.3 | Linear Lookup and score–Softmax–Attention×V | Restricted one- and two-row Models and evidence ready for review |
| I.4 | Simplified GPT-2 combinations | Not started in this work |

| Decision | Status | Scope |
| --- | --- | --- |
| Runtime witnesses | Implemented | Deterministic integer compute; FP32 captures are offline quality references |
| Maximum C | Implemented | Per-row dynamic commitment, computed and constrained in Softmax |
| EXP precision | Candidate | a4/b22/h22 is measured; suitability depends on an application quality target |
| Proof registry | Implemented boundary | Verifier receives a trusted approved graph ID; application owns registration |
| Security and production | Review required | Research parameters and protocol implementation are not independently audited |

This candidate is awaiting review; it does not claim production acceptance.
Previous experiments and native/Hint
POCs remain available as historical research. The new Model API uses
compute-produced request-bound integer contexts; a different request causes
recomputation. Restricted public-input integer Mul, AddMul and Linear Lookup
Models now use the new interface. Their older native/Hint versions remain under LegacyModel;
the new versions do not establish private-input bounds or FP32 equivalence.

Static numeric port metadata, range and conversion checks, and a graph ID
binding topology, numerical configuration and registered static commitments
are implemented for the restricted integer attention Models. Their integer
budgets are not FP32 error guarantees. The deterministic row has max,
rescaling, certified fixed EXP table and constrained zero tail, integer
normalization and a downstream dot product. The component relations use
committed values, range constraints and integer no-wrap bounds; they are
research implementations and not independently audited.

The one-row Model covers one public scalar query and 256 shared 1D keys/values.
The two-row Model shares one score and mask proof and links each row into
separate Softmax and dot reductions. Both traverse the generic Engine. The
proof graph directs operator Claims to committed data boundaries and
routes bound transcript material. The verifier audits at least one successful
opening at each declared operator/root boundary; individual internal
sumcheck and lookup steps remain inside the composite research nodes. See
MODEL.md and MULTIROW.md for scope, timings, evidence and limitations.

Independent integer forward comparisons over captured 512/1024 sequences
cover both layers and all heads. They are numerical checks, not proofs of
full GPT-2 inference. Captured-score Model experiments are offline
reconstructions; they do not prove native QK or capture a native attention
kernel. Native FP32 is a quality reference only.

Remaining review items: assess the graph-level and internal relation/claim
coverage, and decide whether the measured precision tradeoff meets an
application quality target. Never substitute observed sample error for a
deterministic proof bound. See RESULTS.md for the completed test evidence.
