# Actual validation record

Executable source: 6ebdf27485f1a55ce35e1b0592a84881afe383ec;
tree 08f27268af2273dcd18e09154e81358727dafd5f.
Earlier component tests are identified separately; final report and evidence
collection scripts do not change the model executable.

| Saved label | Actual scope | Result |
|---|---|---|
| static-range-specialized | Core configured mean endpoints/capacity | 1 passed |
| sqrt-range-specialized | Graph sqrt boundaries and retained product binding | 4 passed |
| native-row-specialized-2 | Release native-row LN, T64/T512 public inputs and changed request/output | 1 passed |
| frozen-stage-ci64 | T64 Commit/Inference and frozen integer output | 1 passed |
| research-model-ci64 | **L500/T512**, despite the historical label; 393216 output values | 1 passed |
| final64-model-2 | Full actual Gpt2Block L60/T64 C/I/P/V, integer stages, padding and controls | 1 passed |
| final64-replay | Separate process, same saved T64 proof | 1 passed |
| final512-model | Full actual Gpt2Block L500/T512 C/I/P/V, integer stages, padding and controls | 1 passed |
| final512-replay | Separate process, same saved T512 proof | 1 passed |

The two full Model tests each include 41 proof mutations and six instance-rounding
binding checks, plus request length/output/padding/cross-context and weight/config
checks. These counts are not summed into Workspace's test-harness counts.

## Commands and final regression

All commands run on the authorized test machine with CPU0–15 affinity.
The full Model/replay entrypoints and fixture bindings are in REPLAY.md.
The regular regression uses:

    cargo test --workspace --all-features --locked --offline

Release test-target compilation uses:

    cargo test --release --workspace --all-features --locked --offline --no-run

Formatting uses:

    cargo fmt --all -- --check

Final Debug Workspace completed: 105 harness summaries, 332 passed, 0 failed, 53 ignored. Elapsed 1849.875 seconds; exit0. Release workspace test-target compilation passed (9.125s), and fmt passed (0.769s).
Existing ignored long/fixture tests remain ignored in the ordinary Workspace
command; the required real-model and replay fixture tests are explicitly run.
No ordinary test is made ignored to obtain a passing result.

The explicit basic-bucket entrypoint is independent_bucket_basic_16_and_512.
It checks T16/L16 and T512/L65 construction, capacity, independent initialization,
Commit/Inference, known output prefix and padding. L65 extends the frozen smaller
fixture with zeros, so it is not called an independent real L65 capture.
The separate actual L500/T512 full proof supplies real large-bucket acceptance.

## Preserved failed intermediate records

- Original T512 signed28 input-contract rejection: no unoptimized proof existed
  until the separately recorded signed29 plus retained Score-envelope repair.
- First baseline replay rejected a stale test-only T64 commitment-count assertion;
  the same T512 proof passed after correcting the test to use the bound publication.
- native-row-specialized contains an intermediate unmatched test brace compile
  error; native-row-specialized-2 passed after correcting that test source.
- final64-model at ab592bd stopped before Prove on Score reference index60
  (1552490992285155 versus -3459959920046000). The old oracle included values at
  padding-key positions. Commit6ebdf27 canonicalizes only the declared excluded
  Score domain in the comparison; all active values and final padding remain
  checked. Production computation and proof relations were unchanged.

The final successful proofs were generated after the test-comparison correction.
Raw failure logs remain alongside successful logs; the artifact manifest records
both. No failure is represented as a successful final acceptance.

Final supplemental checks also passed: final-basic-buckets (21.164s), final-chunk-build, and chunk-lookup64-width29 / chunk-lookup512-width29. The 29-bit signed interval exercises non-full highest chunks for both 8-bit and 16-bit composition; each candidate completes proof and verification. These are component checks, not another full Model proof. Raw timings and bytes are in chunk-comparison.csv.
