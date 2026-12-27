# Final validation

Tested executable source: 83d68363485245a5aa4148584a1e924bbb96d13b.
The delivery changes after this source are documentation/evidence only.
All compiled source, manifests, test fixtures and new reproduction scripts
were compared byte-for-byte to the tested commit. See source.sha256
(SHA256 6d219c59b7c69000d49d351cfd21f086afd4b2229b74ccc2db8712d084aa4754).

| Command / entry point | Actual result |
| --- | --- |
| cargo test --workspace --locked --offline; RUST_TEST_THREADS=1 | exit 0; 312 passed, 0 failed, 49 explicitly ignored |
| Workspace targets | 97 test targets plus 6 doc-test targets |
| cargo test --workspace --release --no-run --locked --offline | exit 0; test targets compiled, not counted as executed tests |
| cargo fmt --all -- --check | exit 0 |
| real_60_independent_bucket_model, Release/research-test-hooks | passed C/I/P/V, 196608 integer entries, 31 proof mutation controls and statement/configuration controls |
| independent_bucket_saved_proof_verifier, separate process | passed on saved proof and publication; no proof regeneration |
| independent_bucket_basic_16_and_512 | passed Commit/Inference and padding/reference checks |
| projection_precision_budget_changes_dag | passed |

T16 used L16. T512 used L65: the original 60 real input rows followed by five
zero rows supplied as valid inputs. Its first 60 outputs match the reference;
positions beyond L65 are zero. No native 512-token quality experiment or
512-token proof is claimed. T64 has the full real 60-token proof.

Negative controls include missing c_fc relation/whole proof, output/input
changes, wrong static c_fc weight/bias, incompatible precision, altered
publication identity, missing LN2/Rescale/projection/upstream branches,
normalization/EXP/Mask/range controls and wrong request length/context.
The new unit test covers exact bias alignment, padding, malformed precision
and a value outside the enforced input contract. Existing ignored fixture
and historical long tests remained explicitly ignored; no regular test was
changed to ignored.

Intermediate failures are preserved, not counted as final passes:
the first independent verifier test expected two static authentication
commitments instead of eight; a later added memory-log call was placed in
the wrong test scope and failed compilation. Both were fixed before the
final source. Workspace compilation/execution and final real-model run all
passed on the source above. No security parameter or mathematical constraint
was relaxed.
