# Saved RNE replay evidence

This checklist inspects existing successful artifacts only. No proof or
verification was rerun to assemble it. Raw inputs, outputs, checkpoint files,
proofs, binaries and full logs remain in the authorized internal evidence
store, outside Git.

## Retained and checked

- Original successful proof: 23,171,468 bytes; SHA256
  e9fa2d58779093fd7ebcc4581dc6b46d6cc491b90945f3ec1ef8e9f2829d6086.
- Saved public commitments and approved bucket identity.
- Public input: signed little-endian i64, Q12, 60 x 768. It is exactly
  the first 60 rows loaded by the measured fixture.
- Public output: signed little-endian i64, Q12, 64 x 768. Request L=60,
  selected bucket T=64; the final four output rows are zero.
- Measured verifier executable, SHA256
  2ed2865e2838eeac2e9d5e7c509d7397e5e144292f9738b8b6e0ea80bf04ad4b;
  it equals the executable digest recorded by the successful model run.
- Every external static weight/bias/table file used by published_fixture(),
  its compiled LN1 fixture, Cargo.lock, source commit/tree and source checksums.
- GPT-2 checkpoint pin:
  openai-community/gpt2@607a30d783dfa663caf39e06633721c8d4cfcd7e;
  model.safetensors SHA256
  248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b4733f2dc5689bddf054ad.
- Same-run FP32 capture digest and independent integer reference provenance.
- Original model timing/memory log, separate-process verification log,
  bucket and configuration checks. Complete Workspace logs are separately
  covered by the final delivery manifest.

The internal replay/manifest.json records 32 files, sizes and hashes, plus
the request shape, precision, DAG, source and security configuration.
Its SHA256 is
edd667d94290ff784dc37e4560a1f7c4b244f02ffbce820b8040b05e388745ab.
replay/checksums.sha256 has SHA256
90d2a69136d85730d8690f605ced59e89d3628045277474c962dc329139dd5a2.

## Reverify the saved proof

After obtaining the normal test-machine allocation, use the retained evidence
root supplied internally to the reviewer:

    sha256sum -c "$EVIDENCE/replay/checksums.sha256"
    bash "$EVIDENCE/replay/verify-existing.sh"

The second command uses the preserved executable and fixture environment,
loads the existing proof/commitment/identity and public statement, and invokes:

    measured-model-test independent_bucket_saved_proof_verifier --ignored --exact --nocapture

It does not generate a proof. This exact verifier test already passed in a
separate process; final/independent.log records the result (3.41 seconds).
It loads the saved publication without recommitting it, then performs the
existing 15 static authentication commitments. Those are part of this
verifier entry point, not fresh model proving.

The generated replay script was inspected and retained, not executed again.
It contains authorized internal paths and is intentionally not published.
For relocation, preserve the fixture environment and adjust paths only;
check all file digests first. Source reconstruction uses tested commit
19c5aa982d6fc6fc2bdd5b9ea3a056aad80e955d and the research-test-hooks build
command in run.sh.

## Old floor evidence is separate

replay/old-floor-manifest.json identifies source
189feacca7f73a0acce6faadcaaf1d90ed212258 and preserves its proof, public
commitment/identity, verifier and Q26 terminal output. Its SHA256 is
14116334528191086aef82c961f77d94ea583553d7a9e002e31f66d47a87d270.
It is the old floor prefix ending at c_proj, not a complete RNE Q12 Block.
No cross-semantic proof compatibility is claimed. The offline old-floor
complete-Block numerical composition is also explicitly labeled as such.
