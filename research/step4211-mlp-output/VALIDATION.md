# Final validation

Tested source: 498aa8def38b65f45666d11568360f028dbd8cc4.
Tested tree: 9a309fb1e978012644caba41f177eecec9175e35.
source.sha256 pins all tracked Rust source and Cargo manifests/lock.
Final report changes are documentation/evidence only; no executable source,
dependency, fixture input or test target changes follow this measurement.

| Execution | Actual result |
| --- | --- |
| Formal real60/T64 Gpt2Block C/I/P/V | passed, exit 0 |
| Separate process saved-proof verification | passed; no proof regeneration |
| Independent Q26 reference | 49152/49152 equal, including padding |
| Preserved GELU reference | 196608/196608 equal |
| T16/L16 and T512/L65 build/Commit/Inference | passed, capacity/prefix/padding checked |
| Changed publication quality budget | distinct DAG; incompatible verifier rejected |
| Workspace ordinary runtime | 103 target summaries, 317 passed, 0 failed, 50 ignored; exit 0, 904.03s |
| Workspace Release test targets, no-run | passed, exit 0; compilation only |
| Default production library, no default features | passed, exit 0; compilation only |
| cargo fmt --all -- --check | passed, exit 0 |

The actual formal test performs 38 proof-mutation rejections, including missing
c_proj proof/relation, missing GELU merge/chunk, altered upstream claims and
existing mask/range/lookup/normalization controls. Additional statement and
configuration checks reject wrong output/padding/input/request length,
cross-request context, changed real c_proj weights/bias, bias precision,
incompatible input precision and static publication identity.
The generic affine downstream test separately rejects changed claim values
and points. All ordinary tests (including the new units) ran on final source.
Targeted pre-freeze checks and the intermediate T512 failure are retained
and are not presented as final acceptance.

The 50 ignored tests are explicit fixture-dependent or historical long tests.
Four fixture tests are run explicitly by run.sh in separate invocations.
The pre-freeze compute-only fixture also ran; it is not added to the Workspace
ordinary-pass count. No existing regular test was changed to ignored.

Proof SHA256: 741ef5f36e01fff7078924512af4a4fc0130d5df0a45d484c2138fad5a8c0a16
Measured full-model test binary SHA256: ba81f5044437886251d19a66507fc099817e810d82791cf04e9ce7ddc0bcca40
Raw logs and binary remain in authorized storage; manifests use relative
artifact names. Public log copies remove private machine paths. Both are
distinguished by their hashes. Scope timers may nest; the report uses actual
top-level counts, not sums of nested counters.

No complete T16/T512 proof, 512-real-token accuracy study, second residual,
new security-parameter study, or compatibility with the prior GELU-only proof
is claimed. The extended model intentionally uses new DAG/publication/proof
identities. All existing upstream integer relations and GELU values remain
unchanged; the scheme-A bound is a mathematical consequence, not a new
approximate normalization scheme.
