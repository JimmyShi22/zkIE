# Responsibility map and preservation checks

The production change is confined to model organization. Core, Graph and Engine
source, Cargo dependencies, numeric configuration and protocol labels are
unchanged relative to `961bddbc`. `model/block.rs` retains the sole `Model`
implementation and component ownership; trait methods dispatch to private
responsibility methods because Rust trait implementations cannot span modules.

| Module | Responsibility |
|---|---|
| block/types.rs | Public Block I/O, statement, contract, commitments, witness and proof fields; original serialized field order/annotations retained |
| block/builder.rs | Frozen instance construction and existing DAG binding |
| block/commitment.rs | Original static commitment lifecycle body |
| block/compute.rs | Original deterministic forward computation and witness retention |
| block/prove.rs | Existing dynamic registration and reverse proof composition |
| block/verify.rs | Existing verification lifecycle body |
| block/publication.rs | Public commitment encoding/loading, approved-bucket construction and request checks |
| block/serialization.rs | Exact v39 current proof encoder/decoder |
| block/research.rs | Existing research-only legacy readers, statistics, mutations and trace access; whole module feature-gated |
| block/wire_format_tests.rs | Original format regression tests, names and assertions retained |

The original 94 method/test bodies were compared after ignoring whitespace and
module qualification (`super::` to `crate::model::`). No computational body was
changed; four private lifecycle dispatch methods were introduced. Proof fields,
serde annotations, v39 prefix and serialized tuple order were retained. This is
a source-organization check, not a cryptographic review; actual replay is a
separate required acceptance record.

## Shared operator audit

- LN1 and LN2 use the same model `LayerNormComponent`, model graph construction
  and Graph Tensor LayerNorm. LN2 retains the preceding Rescale and shared-skip
  input/chunk composition.
- QKV, attention projection and MLP invoke Graph Linear direct-claim methods.
  c_fc and c_proj are instances of the same `model/mlp.rs::Component`.
  `model/linear.rs` stores shared static commitment data, not another protocol.
- LN2 and final MLP conversions use Graph `rescale/configured`, which invokes
  Core `constant_floor`. No model-specific division protocol was introduced.
- Both residual relations use Graph Add's scaled bound/linear relation and
  Engine Claim collection. Different integer loops remain in `residual.rs`
  (Q12 aligned into Q51) and `block_output.rs` (Q12 plus Q12 after conversion).
  They are not claimed to be a single computation loop; changing these tested
  paths was unnecessary for the organization-only task.
- `graph/layer_norm.rs` builds the instance graph; `model/layer_norm.rs` adapts
  execution. Similar names reflect different ownership, not duplicate proof
  implementations. Existing layout/chunk glue remains model composition.

The reduced `gpt2-block` and `poc-arithmetic` crates remain regression models
for bounded small shapes and Engine integration. They do not provide competing
real GPT-2 Model entries. Their tests remain in the Workspace run.

## Research and tests

Twenty-one original fixture integration tests split into 11 historical Softmax
component tests and 10 full-Block tests. Fixture/lifecycle/replay/contracts have
separate files; assertions and ignored annotations are retained. A first compile
found `check_pcs_parameters` inaccessible from replay after the split. It was
moved to the shared fixture module with its original feature gate; the initial
failed log is preserved and subsequent checks are recorded in the report.

The independent numeric implementation moved byte-for-byte to
`research/common/numeric.py`. The historical kernels import is retained as a
shim, and the .18 caller now records the new source path. Old reports/hashes are
not rewritten. New shared launch tooling chooses current test names without
choosing fixtures, numeric parameters, resources or security configuration.
