# Round two — paused for width/layout decision

Production base and remote PR head remain **79e48cc8a19cb517386155cefa867befc0170927**. Local experiment source **7c5d5dd432d278a588ec8f48c284149533c79e83**, tree **d11a78524b995e4646c60c08e611bf517d445058**. No production numerical/proving implementation is changed. This is not second-round full-model acceptance.

## Static premise and local scope

Existing model construction checks the certified c_fc output bound against GELU input_abs_bound=1,378,585,286,400. With shift12 and half-offset2048, signed Euclidean floor gives quotient[-336568673,+336568673]. Thus signed30 covers it, and nonnegative tail max336548193 fits29 bits. These are contract bounds, not captured extrema. Sign reuse, tail selection and other GELU relations are unchanged/not yet migrated.

The research-only example takes the same frozen 4.2.14 c_fc tensor, selects one native64×1024 feature chunk, computes the declared quotient and tail, then tests existing generic Range proof/verify at44,30/29 and32 bits. It uses real value commitments,32-bit research/10PoW,PCS16,CPU0–15,Release. Source commitment is outside the measured proof call. This measures two Range components, not shared-bit rescale, complete GELU, or complete Block. Full configuration/Claim integration has not been performed.

Existing chunk capacity at n=16 is16 bit planes per domain:44→16+16+8+4;30→16+8+4+2;29→16+8+4+1;32→16+16. No high-bit padding relaxation or new range protocol was added. Candidate proof intervals are different, but all contain the authenticated upstream valid values. Integration must retain that source contract and all bindings.

Three interleaved local measurements per variant, every proof verified. No negative result was hidden and no disputed candidate selected.

| Variant | Median Prove s | Min–max s | Median Verify s | Bytes | C/O/Merge |
|---|---:|---|---:|---:|---|
| signed44 | 1.028677043 | 1.027936650–1.046531915 | 0.010351851 | 161067 | 4/5/4 |
| signed30 | 0.705949422 | 0.703978887–0.709924136 | 0.009732609 | 154011 | 4/5/4 |
| signed32 | 0.751875946 | 0.749032258–0.752639783 | 0.006073344 | 95979 | 2/3/2 |
| tail44 | 0.887953311 | 0.887574882–0.894033093 | 0.009392944 | 161387 | 4/5/4 |
| tail29 | 0.591912504 | 0.591594826–0.594264931 | 0.008645411 | 149830 | 4/5/4 |
| tail32 | 0.656490201 | 0.654552218–0.656493834 | 0.005647140 | 95595 | 2/3/2 |

Tight30/29 pair medians sum1.297861926s versus aligned32 pair1.408366147s: alignment is8.51% slower here. It reduces pair proof bytes303841→191574 (36.95%), C8→4, O10→6 and Merge8→4. Both improve over44-bit pair1.916630354s. Separate protocol timings are summed only to compare these two independently timed component proofs; this is not an end-to-end prediction.

The larger aligned domain proves more bit cells but uses fewer chunks/PCS calls; those observed counts explain the competing cost factors, not a proven attribution of every timing difference. Warm repetition ranges are recorded; the first signed44 measurement is slower than the next two. Normal full-model memory and throughput are unmeasured for these candidates.

## Decision stop

The explicit second-round rule requires a pause on a slower candidate or uncertain tradeoff. Alignment is slower than tight widths but produces smaller proofs. Recommendation for the stated Prover-time objective is to continue30/29 first; choosing32 for verifier/proof-size cost remains a legitimate user decision. Neither is merged, discarded, or enabled. Await Jimmy before production integration or further optimization.

Other listed topics (complementarity clipping, native LN row domain, linear auxiliaries, same-point claim duplicate rate, witness copies) are **not evaluated in this paused round**. No second-round full C/I/P/V, independent saved-model verifier, Workspace regression, T16/T512 acceptance or remote push is claimed. Round-one delivery is complete and unchanged.

## Reproduce and directory check

```sh
cargo build -p zkie-core --example step4215_range_compare --features research-test-hooks --release --locked --offline
ZKIE_RANGE_SOURCE="$FROZEN_FC_Q24" taskset -c 0-15 "$TARGET/release/examples/step4215_range_compare"
```

The input/binary/log hashes are retained in local-evidence.json and the authorized internal evidence archive. Experiment is physically Research, registered only as an explicit example requiring research-test-hooks; no formal library export, Engine/model dispatch or reverse dependency. Core's formal algorithm is unchanged. Start-of-round architecture/inventory reviewed; local checkpoint inventory includes the research example. No push is made until the decision and applicable final acceptance. Prior full-model proof and round-one evidence are preserved.
