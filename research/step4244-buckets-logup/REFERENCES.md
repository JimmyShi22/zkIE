# External design reference

The publicly accessible DeepProve repository snapshot at revision
`f79de4324971855517f98f1bad96be33ed87d058` was consulted for the high-level
separation of table multiplicities, query dimensions and mapped evaluation
claims. Relevant paths include `zkml/src/lookup/context.rs`,
`zkml/src/lookup/logup_gkr/circuit.rs` and
`zkml/src/lookup/operation/generic_{prove,verify}.rs`.

Repository: https://github.com/Lagrange-Labs/deep-prove

Its LICENSE contains restrictions beyond a conventional permissive open-source
license. No DeepProve source code is incorporated into this implementation.
The zkIE implementation extends its existing indexed lookup and tensor
components; no claim is made that it reproduces DeepProve's GKR protocol.
