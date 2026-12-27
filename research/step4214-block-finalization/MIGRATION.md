# Structure and responsibility changes

| Location | Change | Responsibility retained |
|---|---|---|
| config/precision.rs, parameters.rs | Explicit LN/external rounding, layer identity | Models instance configuration; no inherited global default |
| model/block.rs | Own all operator states; borrowed composition views; cross-operator timers; I/O contract | Unique public Model lifecycle |
| model/qkv.rs, attention_score.rs, causal_softmax.rs | Local State + borrowed View; construction bundles consumed | Graph composition in Models; no owned upstream execution subtree |
| model/publication.rs | Definition v9 binds all policies and layer index | Approved model identity |
| model/residual.rs | Use actual LN1 input contract instead of default q12 configuration | Model instance wiring |
| graph/ln2.rs, causal_softmax.rs, linear.rs | Forward explicit policy and freeze numeric contract | Model graph assembly |
| Graph numeric contract / NodeConfig | Append explicit Floor encoding without reassigning prior encodings | Static numerical identity |
| Graph rescale/configured.rs | Single Core Witness with borrowed quotient/remainder access | General conversion adapter |
| Graph rescale/floor.rs → relation.rs | Rename configurable relation module/types; preserve IDs/field order | General mathematical relation adapter |
| Graph nearest_rounding → research/nearest_even.rs | Move old standalone nearest-even arithmetic; four historical regression-node imports updated | Historical reduced arithmetic, outside formal 124M path |
| model/ln2 | Remove redundant remainder layout and beta storage | Reuse single Tensor LayerNorm and independent Rescale |
| docs/architecture, docs/development | Mixed policy, ownership, strict-vs-observed I/O and module rules | Current engineering contract |

Core's constant_floor namespace and transcript labels remain intentionally stable even though its frozen offset supports Floor/nearest. Historical identifiers are not renamed cosmetically. All formal Linear, LayerNorm, Add and Rescale instances continue sharing their existing implementations. Research histories and archived tables/proofs are preserved, not mass-moved.

Models→Engine→Graph→Core remains one-way; no model-specific Engine dispatch was added. Engine still owns execution resources and generic request/claim collection. Existing source-aware consumer merges, public terminals and virtual reductions remain; no speculative deduplication based on equal sampled values.

The remaining nested names in metric scopes describe historical instrumentation paths, not runtime component ownership. Construction bundles exist only during assembly or under standalone test adapters. Executing Block stores states flat. A later naming-only cleanup is not used to justify another full regression in this round.
