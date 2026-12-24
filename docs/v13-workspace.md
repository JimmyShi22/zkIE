# Historical workspace notes

For the current organization see [workspace architecture](architecture/workspace.md). The notes below record earlier iterations.

# V2 workspace architecture

Dependencies run from Models through Engine and Graph to Core.

- `zkie-core` owns reusable mathematical and proof components. Range,
  Boolean and multipoint components use checked multilinear shapes; 256-lane
  legacy transcript domains remain unchanged and other shapes use versioned
  domains. Core has no Graph, Engine or model dependency. Its current backend
  boundary still uses concrete WHIR and Goldilocks types.
- `zkie-graph` owns DataNodes, OpNodes, graph construction, Claim routing,
  relation semantics and numerical constraints. The composable execution,
  plan, state and serialization now have separate module scopes; this is not
  a general plugin ABI. Range propagation remains conditional on the runtime
  constraints actually enforced by relations.
- `zkie-engine` owns the deterministic Model contract, request-bound integer
  context, replaceable scheduling boundary, timing and generic storage. Both
  observed and unobserved dispatch use a supplied Scheduler. Current relation
  objects use `Rc`; no parallel, GPU or heterogeneous execution is claimed.
- `models/gpt2-block` is the reduced full Block, with explicit per-instance
  configurations and only the validated 3-token, width-4, two-head, Q8 shape.
- `models/poc-arithmetic` is a small configurable exact fixed-point Model
  using the same Model and composable Claim execution interfaces.

The old native-Hint execution path, LegacyModel, opening-only legacy POCs and
compatibility forwards have been removed. Offline calibration and historical
research reports remain. Historical reports and scripts refer to their own
source revisions, not necessarily to commands available in this revision.

See [node precision](node-precision.md) and
[the model guide](v13-adding-model.md). Static declarations do not by
themselves prove ranges. Committed/virtual data and every required claim must
still be routed, reduced or authenticated by the graph's real relations.

The reduced Block reuses a previously validated, commitment/spec-bound plan
and Compute program; a mismatch is fully revalidated. The Scheduler still
drives execution and the graph's actual relations remain responsible for
their checks. Builder primitive interfaces return errors for invalid slots.

## Tensor operator granularity

The default graph operator represents a complete tensor-level mathematical relation. Its implementation owns the internal compute and proof relations. Split an operator only when there is a concrete benefit such as independent scheduling, shared data, commitment boundaries, or Claim reduction. The current LayerNorm operator is an experimental example; its tensor plans and measured limits are documented in the tensor research directory.
