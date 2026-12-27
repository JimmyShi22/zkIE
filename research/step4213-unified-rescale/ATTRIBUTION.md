# Fixed-input rounding attribution

Only frozen baseline-RNE inputs/intermediates are used, excluding padding. Each comparison holds the site input fixed; the fully migrated model naturally has different downstream inputs. No extra complete inference or proof was run.

| Site | Old to new | Effective elements | Even-floor-quotient half ties | Integer changes |
|---|---|---:|---:|---:|
| ln1.normalize | Floor to half-offset | 46080 | 16 | 23020 |
| ln1.affine | Floor to half-offset | 46080 | 27 | 22945 |
| softmax_shift | RNE to half-offset | 21960 | 0 | 0 |
| shared_residual | RNE to half-offset | 46080 | 0 | 0 |
| ln2.normalize | Floor to half-offset | 46080 | 20 | 23160 |
| ln2.affine | Floor to half-offset | 46080 | 36 | 22744 |
| gelu_input | RNE to half-offset | 184320 | 17 | 17 |
| mlp_output | RNE to half-offset | 46080 | 0 | 0 |

Every changed integer increases by exactly one output unit. RNE to half-offset changes precisely the half ties with even Euclidean floor quotient. Floor to half-offset changes every remainder in [2^(s-1),2^s), including non-ties. The four LayerNorm product conversions therefore change roughly half their values, despite only tens of even-quotient ties.

The complete-model error difference cannot be assigned solely to the 17 GELU half ties: normalization/affine changes propagate downstream. This local table is not an additive decomposition of end-to-end MAE.

The archived Step 4.2.12 Floor splice is a historical comparison path with its then-current upstream conversions. It is not this task's uniform Floor, which changes every identified true downscale while retaining mathematical mean/root/inverse Floor and static table quantization.

attribution.py recovers LN auxiliary integers from frozen inputs and checks saved LN outputs; it recovers the existing deterministic Softmax C from frozen Score and checks the saved probability tensor. No new candidate or proof is evaluated. CSV/JSON preserve ties, upper-half remainder counts and source hashes.

Reproduce: python3 research/step4213-unified-rescale/attribution.py --numeric "$BASELINE_RNE_TENSORS" --fixtures "$FIXTURES" --out "$RESULTS"

See SOURCES.md: FlashProve specifies half-offset; DeepProve's 82fdc64 / #94 concerns nearest-even. They are different tie rules.
