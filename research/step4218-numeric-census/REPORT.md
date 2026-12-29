# Step 4.2.18 — Full GPT-2 Numeric Range Census

This is a research-only numeric census, after the independently completed
[4.2.17.11](../step421711-metadata/REPORT.md). No proof was generated, no production
operator/configuration/decoder/protocol changed, and no formal multilayer Model
or T1024 bucket was added. The existing binding Review remains separate.

Source: `5164a8db9197ed8b2e37259e19b84bb2045625f6` (execution-file hashes are in
[provenance](results/provenance.json)). The research source was copied into the
leased checkout before that local commit; the executed census/kernel bytes match
that commit exactly. Final aggregation/coordinate inspection and results/documentation are a separate commit; they read saved arrays without rerunning inference. Published CSV line endings are normalized to LF; raw archive CSV hashes describe the original CRLF exports.

## Method and scope

Pinned real `openai-community/gpt2` checkpoint
`607a30d783dfa663caf39e06633721c8d4cfcd7e`, complete safetensors SHA256
`248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`.
All 148 learned parameter arrays are used. The checkpoint also stores twelve
causal-mask buffers; attention uses the same causal index rule, not learned
weights for those buffers. FP32 uses the original eager Transformers forward,
eval/no dropout/no cache, one CPU thread. The tied head is exactly the native
final hidden state multiplied by WTE transpose.

The independent Block reference is reused: Scheme A constants, floor mean,
`isqrt(square_sum+128849)+1`, target `464943848`, floor normalization/affine;
Q51→Q12/Q24→Q12/Q26→Q12 and Softmax Q51→Q14 use half-offset Floor. Frozen Q15
EXP and Q14 GELU half-tables are reused byte-for-byte. Static weights use the
existing Q12 nearest-even quantization; attention projection Bias is Q51.

The complete integer chain is WTE/WPE Q12 add → twelve existing Block arithmetic
compositions → Scheme A Final LN Q12 → tied WTE Q12 LM head → Q24 logits → direct
integer argmax at the last valid token. Wider arithmetic continues out-of-contract
samples; it does not make them valid inputs to the current production graph.
Exact dots use binary64 integer partials only when their absolute-product sum is
below 2^52; larger dots split into base-2^15 digits and reconstruct in Python
integers. Signed boundary and large/batched-dot tests compare against Python
integer dot products. No clipping, modular wrap or implicit precision reduction.

The primary embedding path quantizes WTE and WPE separately and adds their Q12
integers, so the same WTE array is used for embedding and LM head. This is a
**numeric candidate for the new full-model boundary**, not an assertion that it
matches the historical Block0 input quantized after FP32 addition. That difference
is explicitly measured, including one full-chain alternative-order comparison.

Nine cases cover prose, code, multilingual and numeric text, plus the preserved
prior random-token case: L13/T16, L16/T16, L60/T64, L64/T64, L500/T512 (two inputs),
L512/T512, L997/T1024 and L1024/T1024. Text templates/truncation are reproducible.
1024 is research-only. Nonfull cases compute active causal rows, with zero padding
implicit outside L; no formal padded graph was executed. LayerNorm zero-padding
and Softmax causal behavior have component checks. This is not a claim of full
production T1024/12-layer validation.

## Evidence and numeric results

See [cases](results/cases.csv), [per-case/per-layer ranges](results/ranges.csv),
[stage maxima](results/stage-maxima.csv), [precision errors](results/errors.csv),
[contract violations](results/contracts.csv), [capacity](results/capacity.json)
and [embedding-order comparison](results/embedding-order.json).
Min/max and signed widths are exact integers; quantiles use float64 statistics.
Range percentiles are absolute integer units with explicit fractional precision.
FP32 errors use dequantized values. Score comparisons exclude future causal
positions; probability comparisons include their exactly-zero entries. Other
error rows cover all active tokens/features. No average of case quantiles is
presented as a pooled quantile.

| Input | L/T | Logits MAE | Max | P99 | P99.9 | RMSE | Top1 |
|---|---:|---:|---:|---:|---:|---:|---|
| prose-13 | 13/16 | 0.324682 | 0.386624 | 0.361015 | 0.371791 | 0.325024 | same |
| code-16 | 16/16 | 0.286054 | 0.368829 | 0.330233 | 0.346297 | 0.286615 | same |
| multilingual-60 | 60/64 | 0.014768 | 0.070856 | 0.046862 | 0.058478 | 0.018433 | same |
| numbers-64 | 64/64 | 0.148414 | 0.272781 | 0.220799 | 0.243052 | 0.151870 | same |
| prose-500 | 500/512 | 0.057065 | 0.170002 | 0.120943 | 0.142033 | 0.063222 | same |
| code-512 | 512/512 | 0.791177 | 0.976060 | 0.863967 | 0.926613 | 0.791726 | same |
| multilingual-997 | 997/1024 | 0.272237 | 0.396674 | 0.338891 | 0.360795 | 0.273674 | same |
| numbers-1024 | 1024/1024 | 0.835249 | 0.941016 | 0.899600 | 0.918987 | 0.835735 | same |
| prior-random-500 | 500/512 | 0.648899 | 0.736540 | 0.690999 | 0.705591 | 0.649140 | same |

Top1 agreement is **9/9** last-token cases; mean Top5/Top10/Top50 overlap is **97.78% / 96.67% / 100%**. These are nine samples, not a population accuracy estimate. Full signed mean errors are in `cases.csv`. There are 6,930 range records and 1,647 FP32 error records.

The prior 500-token embedding changes 95,372 of 384,000 input integers when quantization is moved before addition, each by at most one Q12 unit. The full-chain old-order comparison has logits MAE 0.655863 versus native, compared with 0.648899 for shared-Q12 embedding; the two integer outputs differ by logits MAE 0.006964 and Max 0.013753. Both keep the same Top1 on this case. This does not establish a universally preferable order.


## Observed widths versus static contracts

| Tensor (all cases/layers) | Fraction bits | Observed minimum | Observed maximum | Minimum signed bits |
|---|---:|---:|---:|---:|
| embedding.sum | 12 | -19,075 | 16,539 | 16 |
| input | 12 | -669,122 | 12,297,073 | 25 |
| ln1 | 12 | -38,782 | 40,591 | 17 |
| q | 24 | -253,627,792 | 239,143,168 | 29 |
| k | 24 | -563,658,985 | 527,751,424 | 31 |
| v | 24 | -222,493,506 | 222,874,510 | 29 |
| score | 51 | -583,202,294,946,627,502 | 719,006,709,951,832,017 | 61 |
| probability | 15 | 0 | 32,768 | 17 |
| context | 39 | -7,290,667,204,608 | 7,303,151,943,680 | 44 |
| attention_projection | 51 | -5,710,684,859,270,004,736 | 356,874,135,287,139,817 | 64 |
| residual | 51 | -522,783,993,689,994,178 | 6,760,505,118,514,479,104 | 64 |
| shared | 12 | -950,939 | 12,297,287 | 25 |
| ln2 | 12 | -13,540 | 81,243 | 18 |
| fc | 24 | -510,599,522 | 1,054,266,787 | 31 |
| gelu | 14 | -2,786 | 1,029,556 | 21 |
| projection | 26 | -9,489,157,474 | 156,657,998,185 | 39 |
| mlp | 12 | -579,172 | 9,561,645 | 25 |
| output | 12 | -1,110,987 | 12,297,073 | 25 |
| final_ln.output | 12 | -956,526 | 1,133,615 | 22 |
| lm_head.last_logits | 24 | -5,317,421,154 | -972,379,873 | 34 |

These are observed values only. There are **244 case/layer/consumer records with at least one contract violation**, including LN inputs and some Q/K/V contracts; this is not a count of failing proofs. No recorded numeric tensor exceeded signed64 or the Goldilocks centered interval in these samples. Exact wide arithmetic still guarded intermediate products/sums and checked larger cases in unit tests. Token/channel extrema and first out-of-range coordinates for every saved Block output are in [hidden-locations.csv](results/hidden-locations.csv); per-LN consumer violations are in `contracts.csv`.


LN1 signed16 and LN2 signed19 are insufficient beyond Block0. The 20–24-bit
candidates also do not cover the observed middle-layer Hidden State. The minimum
observed shared Q12 width is signed25; `suggested_sample_bits` adds two guard bits
for a **calibration suggestion only**, not a proven population bound. Final LN
Gamma needs signed18 (Q12 integer maximum 71,350), unlike the current signed17
Block affine-weight contract. Later K/V exceed their current signed29/signed28
contracts. Retaining the fractional precision does not by itself resolve these
range mismatches. For example, merely pairing observed-width signed29 Q with signed31 K gives a generic 64-term absolute bound of 2^64, beyond the centered field, even though sampled Score values need only signed61. Per-layer numerical contracts cannot be chosen from these sample widths alone.

The old Block0 producer bound ±210,054,178,464 (signed39) is a static contract,
not a sample maximum; it does not imply even a signed24 consumer. The new
conditional per-layer intervals use actual frozen weights and absolute sums,
not observed activation extrema. They are intentionally conservative and often
do not imply the current Q/K/V consumer intervals. These are arithmetic bounds,
not a new accepted full-model proof contract.

For candidate signed input width b, the exact floor-mean radicand bound used is
`ceil(768*(2^b-1)^2/4) + 768 + 128849`. Required radicand widths for b=16,19,20,
21,22,23,24 are 40,46,48,50,52,54,56 respectively. The current LN2 sqrt48 is
conservative for signed19; it is not sufficient for every wider candidate.
Signed25/26/27 require 58/60/62 radicand bits. These fit the centered field as
nonnegative integers, but do not solve all other conversion/accumulation bounds.
The existing production validator accepts input_bits only through24; no change
was made to it.

Residual1 separately amplifies Q12 by 2^39. The complete signed24 input interval
has maximum absolute aligned value 2^62, leaving about 2^62 field margin before
adding attention projection. The complete signed25 interval includes -2^24,
which aligns to -2^63, outside the Goldilocks centered interval by 2^31. A narrower
asymmetric interval could avoid that endpoint, but must also budget the projection
sum; this census does not approve one. Guard-bit enlargement to26/27 cannot be
silently adopted while retaining the current single-field Q51 representation.

The static forward table separately propagates actual per-channel absolute
weight/bias sums through Linear, nonnegative P with inference row-sum ≤32768,
and the conservative frozen GELU correction bound. Its assumptions are stated in
`capacity.json`. The inference row-sum bound is **not** substituted for the
broader proof-accepted normalization tolerance. No production constraint is
removed or inferred from this table.

## Recommendations for subsequent model adaptation

- Preserve Q12 interlayer storage as a numeric research baseline; a uniform
  20–24-bit Hidden State contract is ruled out by these samples. Signed25 is the
  sample minimum, not a universal bound; signed27 is only a two-bit calibration
  margin and requires a separate capacity/design decision before formal use.
- Keep the existing fractional formats initially (LN Q12, QKV Q24, Score Q51,
  P Q15, Context Q39, attention projection/residual Q51, MLP Q24/Q14/Q26 and
  output Q12), but do not claim the old ranges support all layers. Q/K/V and
  the Q51 residual path require per-layer static contracts and capacity review.
- Final LN needs independent affine-weight metadata (Gamma at least signed18
  for this checkpoint), and an input range covering its observed last-Block
  output. Its learned weights must not reuse LN1/LN2 identities. The observed final-LN input needs signed22; a wider candidate requires the matching radicand capacity. The tied-head sample logits need signed34, while the independent conditional static head absolute bound is 99571974534 Q24 integers (below the field center).
- WTE Q12 can be stored once and reused for embedding and the Q24 head in this
  numeric implementation. Embedding quantization order is an explicit future
  interface decision; neither this report nor a shared array establishes a
  new static Commitment/publication implementation.
- A common Q12 scale is numerically possible in this reference, but **a unified
  formally supported Block I/O range is not established**. No clamp, extra
  interlayer rescale or precision change was inserted to manufacture coverage.

## Validation, limitations and delivery

Seven research unit tests pass: exact small/large/batched integer dots, signed
ties, nonwrapping add/product, original LN formula, partial-bucket LN padding and
causal/row-sum Softmax. The archived actual-entry-point Block0 comparison has
zero mismatches at thirteen stages on its exact original 500-token Q12 input.
The full-model orchestration then runs all nine cases; this is not a new formal
multilayer Model entry point. FP32 and integer outputs are not expected to be
identical. Sample Top1/TopK agreement is not a text-generation quality guarantee.

No new Workspace/Release/proof regression was needed or run for this
research-only Python change; .11's separately recorded production regression
remains in its own report. No binding/security audit or proof experiment is
claimed here. Large raw arrays, checkpoint and token files stay on the leased
machine; only aggregate results, hashes and reproduction code are committed.

Architecture/Gist checked before work and before submission. All new numeric
code is Research; the only existing reference refactor extracts a reusable LN
kernel and retains its old conversion statistics. Production source is unchanged.
Directory inventory and research index are updated; no architecture change or
Gist edit is required. PR56 stays Draft, no merge.

Internal evidence archive: `zkie-step4218-evidence` (raw arrays 271 MiB plus logs/comparison; not uploaded). Execution logs: `baseline-run.log`/exit0, `all-run.log`/exit0, `finish.log`/exit0, `unit-final.log` (7 pass), `source-pins.txt`. Manager lease `zkie-step4218-census-20261230`; release confirmation recorded after delivery.
