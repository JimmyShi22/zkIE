# Final validation

Tested executable source: 70b009850774655d8164a9315792db3db662b471.
Tested source tree: be6368f1593ded071b05248e0b7c009a097b5fde.
All 475 files in source.sha256 match this commit byte-for-byte.
The delivery report commit changes only documentation and reproduction assets;
it does not substitute another executable tree.

| Check actually executed | Result |
| --- | --- |
| cargo test --workspace --locked --offline | 103 target summaries, 314 passed, 0 failed, 49 explicitly ignored, 0 filtered; exit0; 896.33s |
| cargo test --workspace --release --locked --offline --no-run | exit0; compilation only |
| cargo fmt --all -- --check | exit0 |
| cargo check -p zkie-gpt2-124m-block --lib --no-default-features --locked --offline | exit0; production feature isolation |
| Tensor GELU component tests, Release | 2 passed; boundary/RNE and proof rejection assertions |
| real_60_independent_bucket_model, Release with research-test-hooks | 1 passed; full C/I/P/V, 196608 old-reference integers including Padding |
| independent_bucket_saved_proof_verifier, separate process | 1 passed; saved proof and publication, no proof regeneration |
| independent_bucket_basic_16_and_512 | 1 passed; Commit/Inference, prefix equality and zero Padding |
| projection_precision_budget_changes_dag | 1 passed |

The actual full-model entry includes 35 proof mutation assertions plus changed
statement/context/configuration/static data controls. Component controls now
also substitute the sign, index and tail-difference commitments and reject
missing links. Signed half-grid, zero and cutoff/tail vectors are included.
The retained hook named wrong_gelu_rounding now corrupts the ReLU product
terminal evaluation; it is not claimed as a separately constructed invalid
RNE witness. RNE boundary arithmetic and existing range/affine/product
regressions are separately covered.

No ordinary test was changed to ignored. The four fixture tests above are
explicit --ignored invocations outside the Workspace count. T512 uses L65,
including the existing first60 real rows and five valid zero input rows;
neither a complete T512 proof nor native512 quality is claimed.

Proof SHA256: 5df03b7ba936c2b1fc1f963785eb20c3617c7b093a1fe87b5b2a2dec54b466c4.
Publication SHA256: 6005a7730e384133166f75d0ca403c64f208320d8a351264d6b81377162db3db.
The measured executable was copied before later cache builds and its SHA256
is 18ad5a926eb9c420296511fa5d0a92c21d631dcc5807862753c7a57ab971f219. Raw proof/binary stay in the authorized evidence archive.

The output hash remains
b97f06319c376f43516d741faf86bf756b4dbdb34fb7b02665107e7519c2f68b.
New DAG: b3cbaf7dcc5e09c9932d6868e0f411fe41ba7e1ee8194f348bddad1d368fccd4.
New relation/publication/proof versions are intentional; old proof bytes are
not asserted compatible. The prior baseline remains at e0132694.

artifact-manifest.json records raw and sanitized log hashes. evidence/ holds
sanitized logs, including the initial Rust module-comment compile failure
fixed before the tested source. The first fmt launch lacked the prepared
tool PATH; subsequent formatting and final check passed. Neither launcher
nor initial compilation failure is counted as a passing test.

The H alternative and lower/equal-output-precision tie extension remain
unimplemented. Native lookup PCS and internal counters are measured, while
a separate complete lookup-call wall timer was not added. Only the selected
Q12/Q14/C5 configuration has this full-model benchmark.
