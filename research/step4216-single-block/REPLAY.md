# Saved-proof reproduction

Large artifacts remain in the authorized internal evidence store. They are not
committed to Git. Relative paths and SHA256 hashes are listed in the final
artifact manifest. The separately published functional manifest remains intact.

## Model and verifier entrypoints

Use the pinned source and offline dependencies, the existing fixture environment,
and the saved public request/commitment/proof. The real Model entrypoint is named
real_60_independent_bucket_model for historical reasons; ZKIE_BLOCK_LENGTH selects
60 or 500 and the model selects T64 or T512.

The complete run command (already executed; not needed for replay) is:

    taskset -c 0-15 cargo test --release --locked --offline \
      -p zkie-gpt2-124m-block --all-features --test causal_softmax_model \
      real_60_independent_bucket_model -- --exact --ignored --nocapture

Independent verification of the existing proof is:

    taskset -c 0-15 cargo test --release --locked --offline \
      -p zkie-gpt2-124m-block --all-features --test causal_softmax_model \
      independent_bucket_saved_proof_verifier -- --exact --ignored --nocapture

The archived test binary can also run the second command's test name directly,
with --exact --ignored --nocapture, without rebuilding or generating a proof.
Use the final-verifier-test-bin artifact and the recorded environment.

Required fixture bindings include ZKIE_BLOCK_LENGTH, ZKIE_BLOCK_INPUT,
ZKIE_SCORE_OPERAND_BITS=29, the pinned static weights and reference tensors, and
ZKIE_PUBLISHED_COMMITMENT / ZKIE_PUBLISHED_ID / ZKIE_PUBLISHED_PROOF.
The internal replay-final64.sh and replay-final512.sh freeze the resolved fixture bindings and invoke the archived binary directly. The original env-final64.sh and env-final512.sh are also retained.
PCS uses 16 threads, CPU0-15 affinity; other computation remains serial.
Research security is unchanged: 32-bit / 10-bit PoW.

Each final64/ and final512/ archive contains publication.bin, publication-id.bin,
proof.bin, input-q12.i64le, output-q12.i64le and request.json. Public input has
L*768 signed little-endian i64 Q12 values; output has T*768 values including
padding. Source/tree, length/bucket, scales and format versions are recorded in
request.json. The verifier receives the original request, not a regenerated
proof. Published identities bind weights, graph and configured numerical rules.

## Frozen references and comparison scope

The authentic L500 capture uses the pinned GPT-2 checkpoint recorded in
static-fixture-pins.json and capture500/manifest.json. It was captured at length
500, not obtained by silently shortening a 512-token native forward pass.
Independent integer references, native FP32 capture and token IDs are retained.

Final Model checks compare LN1, fused QKV, Score, probability, attention context,
first residual, shared Q12, LN2, c_fc, GELU, c_proj, MLP Q12 and final Q12 output.
Padding is canonicalized to the declared valid region for stage references.
In particular the old T64 Score oracle retained values for active queries to
padding keys, while the Model consumes those positions only through the fixed
mask. The comparison zeros those excluded Score positions in both views and
compares every active L*L entry, including future positions. This does not change
production inference, mask, proof, or input. Raw unused Score padding values are
not claimed identical to that old oracle. All stored final output and probability
padding values are checked as zero.

## Research-only local reproduction

These examples compose existing protocols and do not select a new model path:

    cargo run --release --locked --offline -p zkie-core \
      --features research-test-hooks --example step4216_chunk_lookup_compare

Set ZKIE_TOKENS=64 or 512, ZKIE_CHUNK_INPUT to the frozen c_fc Q24 tensor, and
ZKIE_CHUNK_WIDTH=32 (or 29 for a non-full top chunk).

    cargo run --release --locked --offline -p zkie-graph \
      --features research-test-hooks --example step4216_native_row_compare

Use the saved native-row component environment; this isolated timing excludes
full-model cross-domain claim routing. Run static_ranges.py with the same pinned
weight fixture to reproduce the conservative interval audit.

collect_results.py EVIDENCE OUTPUT summarizes existing successful logs into JSON
and CSV. It does not run inference or prove/verify.
