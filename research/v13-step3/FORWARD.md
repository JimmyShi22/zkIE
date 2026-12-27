# Deterministic Softmax forward comparison (not Model acceptance)

The forward-only implementation was compared against a separate NumPy integer
implementation using identical captured GPT-2 124M FP32 score inputs. Two
independent validation sequences (one 512, one 1024), layers 0 and 1, all 12
heads, were used. The input score is RNE-quantized to 27 fraction bits. The
causal valid positions alone are processed; native P and same-forward V are
used only as quality references. The model's preceding score calculation and
the downstream V computation are not part of this isolated replacement.

One exploratory configuration was run: EXP index 8 bits, EXP output 22 bits,
and final output 22 bits. This is not an optimized or recommended setting.

| Length | Head instances | Valid items | Integer mismatches | Max absolute P error | Max row L1 | Max row-sum deviation | Max abs Attention×V error |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 24 | 3,151,872 | 0 | 0.0004486442 | 0.001250345 | 0.00000953674 | 0.000864513 |
| 1024 | 24 | 12,595,200 | 0 | 0.0004762709 | 0.001279682 | 0.0000185966 | 0.001245720 |

Errors are observed sample maxima, not formal bounds. Rows in heads CSV include
mean absolute error, per-head maxima and quantized-zero fraction. The captured
failure arrays are empty; any discrepancy causes the script to exit nonzero.
The lookup table uses 4,082 u64 entries (32,656 bytes), cutoff -4,082.
SHA-256: 63ed70e11826e5a884424b5235aa2e0ec02e75dbff54a34575e5c6f7ef18433e.
The initial generator used float64 EXP. An independent 80-digit mpmath.iv
outward-interval pass checks that every table value lies strictly inside its
RNE bin and that the two cutoff-adjacent indices straddle the half-unit
boundary. Exact-rational comparisons are retained in the certificate script.
This depends on the interval implementation and is not an externally audited
certificate. Monotonicity then gives zero for all lower integer indices.

The Rust example operates on one batch of causal rows with a supplied table.
It is not an OpNode proof and does not authenticate the table, prove the zero
branch, enforce a signed field range, or prove absence of modular wrap.
Adapter timings include subprocess and I/O and are not Model benchmarks.

Reproduce on a test host with an authorized resource grant:

```sh
cargo build --offline --locked -p zkie-graph --example softmax_integer_rows
python research/v13-step3/certify_table.py --output "$TABLE_DIR"
python research/v13-step3/compare_rows.py --capture "$CAPTURE" --case random_0_512 --binary "$BINARY" --output "$OUT512"
python research/v13-step3/compare_rows.py --capture "$CAPTURE" --case random_0_1024 --binary "$BINARY" --output "$OUT1024"
```

The capture manifest and input file hashes are checked before reading.
Provenance records input, manifest, adapter-binary and table hashes. Native
probabilities and V are from the same FP32 run, and original captures remain
outside the repository. The interval-audited table and per-head summaries are
included in results; no cryptographic verification or proof cost is claimed.
