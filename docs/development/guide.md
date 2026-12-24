# Development guide

Use the workspace dependency direction described in [architecture](../architecture/workspace.md). Add a reusable mathematical protocol in Core; add operator semantics, data binding and claim routing in Graph; add a generic execution strategy in Engine; add a model by composing those interfaces in a model crate. Do not add model-specific branches to Engine.

Use snake_case for files and directories and PascalCase for types. Put shape, precision, scale, ranges and conversion rules in explicit instance configuration. Tensor operators own their internal relations. Keep public protocol versions, transcript labels and serialized encodings stable unless a separately reviewed protocol change requires a new version.

Run workspace Debug and Release test-target compilation and the tests affected by the change. For structural changes to a verifier, verify an existing saved proof with the new verifier as well as running negative controls. Follow [the testing strategy](../testing-strategy.md); old long-running proofs are stage-gate tests, not automatic daily tests. Use the commit recorded in a historical report to reproduce historical measurements.

The current organization and compatibility report is in [the structure research record](../../research/step421-structure/RESULTS.md).
