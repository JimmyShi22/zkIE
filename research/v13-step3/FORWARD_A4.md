# Same-capture a4 and a8 forward comparison

Both runs use the same two held-out GPT-2 124M sequences, both first layers,
all 12 heads, X fraction 27, EXP output 22 and probability output 22. The
a4 table and cutoff are the same as the restricted attention proof Model.
The independent NumPy implementation and Rust forward implementation agree
for every valid position. The long-sequence forward checks are not full
Model proofs: the proof Model has at most 256 keys per row.

| Length | EXP input bits | Table entries | Valid items | Integer differences | Max probability error | Max row L1 | Max row-sum deviation | Max P×V error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 4 | 256 | 3,151,872 | 0 | 0.00863972 | 0.0198016 | 0.0000150204 | 0.0113021 |
| 512 | 8 | 4,082 | 3,151,872 | 0 | 0.000448645 | 0.00125035 | 0.00000953674 | 0.000864513 |
| 1024 | 4 | 256 | 12,595,200 | 0 | 0.00764126 | 0.0200127 | 0.0000329018 | 0.0225985 |
| 1024 | 8 | 4,082 | 12,595,200 | 0 | 0.000476271 | 0.00127969 | 0.0000185966 | 0.00124572 |

The a4 table occupies 2,048 bytes as u64 values, compared with 32,656 bytes
for a8. In these samples the maximum probability errors are about 19.3 and
16.0 times the corresponding a8 maxima; the P×V maxima are about 13.1 and
18.1 times the a8 maxima. Maxima can occur at different positions. These
numbers are observations, not worst-case bounds, and no application quality
threshold has been supplied. Thus a4 is a compact proof experiment, not a
production precision recommendation.

FP32 X and P and V originate from the same native forward capture; P×V is
reconstructed offline. X is independently quantized to score fraction 27;
the original native QK is not proved by these forward checks. Results beyond
256 valid keys are outside the demonstrated proof Model. The runs use the
fixed a4 table whose values and cutoff have an outward-interval certificate;
the certificate implementation is not externally audited. Per-head CSV,
empty failure lists, capture and binary hashes are retained under results.
The adapter timing fields include I/O and concurrent processes and are not
proof benchmarks.

Run on the designated test machine under an appropriate coordinator grant:

    cargo build --offline --locked -p zkie-graph --example softmax_integer_rows
    python research/v13-step3/compare_rows_a4.py --capture "$CAPTURE" --case random_0_512 --binary "$BINARY" --output "$OUT512"
    python research/v13-step3/compare_rows_a4.py --capture "$CAPTURE" --case random_0_1024 --binary "$BINARY" --output "$OUT1024"

The 8-bit results and reproduction instructions remain in FORWARD.md.


For the captured-score-as-key diagnostic with query 1, every valid quantized
score in these two captures is within the Model static key bound |K| < 2^35;
the largest observed magnitude is 8,007,656,448. Every captured V element
quantized to 12 fraction bits is within |V| < 2^15; the largest observed
magnitude is 20,969. These are coverage measurements, not universal bounds.
Rows with more than 256 valid keys still exceed the demonstrated proof Model
shape. Reproduce the range counts with:

    python research/v13-step3/check_capture_domain.py --capture "$CAPTURE" --output "$DOMAIN_JSON"
