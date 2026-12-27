# Reference implementation review

No third-party implementation was copied.

- DeepProve, pinned source reviewed at f79de4324971855517f98f1bad96be33ed87d058: zkml/src/layers/requant/mod.rs and evaluate.rs. Its Requant organizes fixed-point multiplication, shifting and activation lookup metadata, and evaluates through ActivationLookupData. The multiplier preparation uses its own scaling/chunk conventions. zkIE reuses the organization principle (one frozen conversion contract), not its scaling factors, lookup proof, or assumed rounding semantics. Source: https://github.com/Lagrange-Labs/deep-prove/tree/f79de4324971855517f98f1bad96be33ed87d058/zkml/src/layers/requant
- FlashProve, c0b901329435f3060a9b98720529ef1d5575ae69, functions/ints/project.cu, especially roundKeys and Rounding: the actual integer kernels add a half-shift offset and retain discarded low digits for proof data. They also include biased encodings, clipping and GPU-specific digit layout. zkIE uses explicit signed Euclidean quotient/remainder and existing Goldilocks range/affine protocols; it does not import CUDA, clamping semantics, or a new backend. Apache-2.0 headers were inspected. Source: https://github.com/anthropics/FlashProve/blob/c0b901329435f3060a9b98720529ef1d5575ae69/functions/ints/project.cu

Pinned fetched source files and hashes are retained with internal evidence. Network retrieval failures were followed by GitHub blob API or existing read-only clone access; no generator or alternative protocol was substituted.
