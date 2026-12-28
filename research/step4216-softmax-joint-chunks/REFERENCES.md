# References and provenance

The following public sources are reference material, pinned to DeepProve commit
`f79de4324971855517f98f1bad96be33ed87d058`:

* [Input decomposition](https://github.com/Lagrange-Labs/deep-prove/blob/f79de4324971855517f98f1bad96be33ed87d058/zkml/src/lookup/operation/decomposer.rs)
* [Softmax Lookup](https://github.com/Lagrange-Labs/deep-prove/blob/f79de4324971855517f98f1bad96be33ed87d058/zkml/src/layers/transformer/softmax/lookup.rs)
* [Lookup verifier](https://github.com/Lagrange-Labs/deep-prove/blob/f79de4324971855517f98f1bad96be33ed87d058/zkml/src/lookup/operation/variant/verifying.rs)
* [Requantization Lookup](https://github.com/Lagrange-Labs/deep-prove/blob/f79de4324971855517f98f1bad96be33ed87d058/zkml/src/layers/requant/lookup.rs)
* [Associated ePrint reference](https://eprint.iacr.org/2026/1112) (not
  retrievable through the research browsing tool during this experiment).

The reference separates shifted, value and zeroing chunks, reconstructs input
claims, and uses multiple logical tables. This experiment independently uses
existing zkIE indexed LogUp, affine and projection APIs; it does not copy,
translate, vendor, or depend on DeepProve. The referenced repository has
conflicting package metadata and README/license pointers; its
[custom LICENSE](https://github.com/Lagrange-Labs/deep-prove/blob/f79de4324971855517f98f1bad96be33ed87d058/LICENSE)
has terms beyond the package metadata. This records provenance and is not a
legal conclusion.
