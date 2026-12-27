# Final-source validation

Executable source: 19c5aa982d6fc6fc2bdd5b9ea3a056aad80e955d.
Tested tree: ce5cc33397f4fea4e85fdc2bbc71cc33453644cd.
The subsequent delivery commit changes reports/index/plan only. The complete
tracked crates/models/Cargo source checksum list was rechecked successfully
after report preparation. No numerical or proof run was repeated for docs.

| Actual command / scope | Result |
|---|---|
| cargo test --workspace --locked --offline | 320 passed, 0 failed, 50 explicitly ignored; 103 test-result groups; 937.09 seconds |
| cargo test --workspace --release --locked --offline --no-run | exit 0; compilation only |
| cargo build --release -p zkie-gpt2-124m-block --lib --locked --offline | exit 0; default production library |
| cargo fmt --all -- --check | exit 0 |
| actual Gpt2Block real60/T64 complete C/I/P/V | exit 0 |
| separate process, saved proof and saved public commitments | passed, 3.41 seconds |
| independent per-stage and final integer reference | exact; final 49,152 elements |
| model mutation controls | 41 rejection checks passed |
| T16/L16 and T512/L65 basic Commit/Inference/prefix/padding | passed; no full proof for these buckets |
| frozen quality-budget / DAG check | passed |
| targeted signed RNE shift 39/14 and virtual proof checks | passed |
| native feature-chunk mapping / malformed claim checks | passed |

Workspace numbers count the emitted Rust test-result groups, including
zero-test and doctest groups. Ignored cases were already explicitly ignored
historical or external-fixture tests; none was newly ignored to obtain this
result. The required real fixture tests were separately selected with
--ignored --exact by run.sh. Debug test targets were compiled and executed
by the ordinary workspace command; Release target compilation is not
presented as Release workspace runtime.

The RNE checks include positive/negative half-to-even and adjacent integers:
-1.5,-0.5,+0.5,+1.5 map to -2,0,0,2, with shifts derived from precision.
The final model controls exercise output/request/configuration/static binding,
padding and existing upstream relationships, plus missing skip branch,
altered shared skip claim and altered consumer merge. This is functional
regression coverage, not a claim to exhaust every possible malformed proof.

## Failures retained and corrected

- Initial Core build needed bincode as a normal dependency for the reused
  serialized relation; corrected without changing the lockfile.
- Initial integration had duplicate transcript ports; corrected to reuse the
  operator ports for branches.
- Initial explicit Rescale graph used Requantize on the Port binding and
  failed with 'projection graph shapes'. Port bindings are Identity; the
  Rescale node owns and binds the conversion.
- The previous floor endpoint fixture failed
  model::ln2::tests::ln2_extreme_range_component_proof_and_rejection with
  'RNE output range'. Its positive old endpoint rounds outside the unchanged
  19-bit range. The fixture now accepts the correct RNE endpoints and
  explicitly rejects the old overflowing floor endpoint and both adjacent
  out-of-range boundaries. Only test code changed in 19c5aa9; production
  range constraints were not weakened. The corrected test passed in this
  workspace run.
- Command/package/argument and intermediate compilation errors remain in
  the internal logs, alongside the successful replacements. They are not
  counted as final acceptance.

## Evidence and limits

final/model.log records final timings, integer checks, 41 controls and normal
versus negative-control memory. final/independent.log records the separate
saved-proof verifier. final/buckets.log and final/precision.log record the
additional entrypoint checks. workspace.log records every ordinary test.
Source, raw logs, proof, statement, checkpoint pin, verifier and manifests
are retained internally. REPLAY.md describes saved-proof verification.

Only the real 60-token/T64 case has full-model proof acceptance. The T512
basic case includes five valid zero-input rows after 60 captured tokens;
it is not a 512-real-token performance or proof claim. Old floor proofs are
archived under their old semantics. No multilayer execution, extra RNE
performance optimization or exhaustive formal security audit is claimed.

Internal delivery-evidence.sha256 SHA256: 340688aef6a8d84aff3bb442a16415cb38bb8eb24328a576779aae6eea3d07df.

| Log | SHA256 |
|---|---|
| final/model.log | c475614a961390ae85f1c05bd35296a475c02d3b3dbba6910ee4a6af75f8926a |
| final/independent.log | 32b82594c12e7f1b3ee30ca79fff7a2d6181c088325d2f22a1266fba30933a92 |
| workspace.log | ef7df23d370a3afb85ff8cf3ef0dacaf03e3a9f1abed30e9305a970a3aaedd6f |
| release-targets.log | f11b17d3fb6e41aaf81977908d384cd948b61286f5252899167d47e4e28ba0f8 |
| default-release.log | 512a4d33e739fbf3be124b1ca9994eb88e0dc5a9951d5ff5bb0a9bb9875ecd95 |
| fmt.log | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
