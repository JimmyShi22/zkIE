# Workspace architecture

The dependency direction is Models → Engine → Graph → Core. Upper layers may call lower layers directly; reverse and circular dependencies are not permitted.

* `crates/zkie-core` contains the field and polynomial interfaces, PCS backend and reusable protocols. Protocol source is grouped under `protocols/arithmetic`, `division`, `range` and `lookup`; graph data binding and operator semantics stay outside Core.
* `crates/zkie-graph` defines graph topology, nodes, ports, edges, numeric contracts, claims, planning and the graph adapters for relations. `node/op_node/layer_norm` separates relation assembly, Compute, Prove and Verify. The generic plan runtime retains its existing internal adapter interfaces and closure rules. Graph describes dependencies; changing the Engine execution interface is outside this organization-only change.
* `crates/zkie-engine` supplies the `Model` contract, execution context and verifier, scheduler strategies, storage and metrics. It has no GPT-2-specific dispatch.
* `models` holds model configuration and graph composition. `gpt2-124m-block` has one configurable-shape LayerNorm Model and graph entry. The separate integer reference and legacy graph comparison helpers are test-only. The reduced Block and arithmetic POC remain regression models.

The default OpNode represents a complete tensor mathematical operation. Split it only for a concrete scheduling, sharing, commitment or claim-reduction benefit. Each instance receives an explicit numeric configuration; compilation freezes effective values and binds them to its ProofDAGId. Range assumptions require enforced constraints.

Existing version identifiers and transcript domain labels are verification semantics, not cosmetic names. Dimension-specific historical adapters remain where their existing protocol version or layout requires them; they are not claims of arbitrary-shape support. Historical reports describe their recorded commits.

The complete tracked workspace file inventory for this revision is in [directory-tree.txt](directory-tree.txt). The [development guide](../development/guide.md) describes changes by layer.
