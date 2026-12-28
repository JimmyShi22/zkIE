# Reproduction and evidence

Implementation checkpoint: e63feec7515d01304871971f5939e5d332a92fa1.
Later report-only commits do not change executable Rust sources or dependencies.

All large artifacts remain in the internal evidence archive. They are not
uploaded to Git. The archive contains:

- final64 and final512 proof.bin, publication.bin, publication-id.bin;
- public input-q12.i64le, output-q12.i64le and request.json;
- env-final64.sh / env-final512.sh with the original frozen fixture paths;
- the tested verifier-test-bin and replay-final64.sh / replay-final512.sh;
- static-fixture-pins.json, source/tree record, build flags and raw logs.

Input/output files reuse the exact baseline bytes after the Model test asserts
element-wise equality against those same references. They are not a new native
FP32 capture. The original baseline archives and verifier remain untouched.

With the authorized internal fixture environment, independent replay is:

    bash "$EVIDENCE_ROOT/replay-final64.sh"
    bash "$EVIDENCE_ROOT/replay-final512.sh"

To build the verifier from the tested source instead, source the appropriate
env-final64.sh or env-final512.sh and run:

    taskset -c 0-15 cargo test --release --locked --offline \
      -p zkie-gpt2-124m-block --all-features --test causal_softmax_model \
      independent_bucket_saved_proof_verifier -- --exact --ignored --nocapture

The complete execution entry point is real_60_independent_bucket_model (the
historical test name also handles L500/T512 through its fixture environment).
It calls the formal Gpt2Block Model lifecycle, then checks integers, masks,
configuration bindings and negative controls. Running it regenerates a proof;
independent_bucket_saved_proof_verifier does not.

Component comparison:

    taskset -c 0-15 cargo run --release --locked --offline \
      -p zkie-core --features research-test-hooks \
      --example step4216_joint_rescale_compare

The default comparison uses 2^16 lanes and alternates old/new order three times.
It includes relation witness commitments in its local Prove time. Its proof
bytes include the local roots; it is not a full-model cost estimate.

Exact interval reproduction:

    python3 research/step4216-score-softmax-range/bounds.py

Existing-log collection (does not run tests):

    python3 research/step4216-score-softmax-range/collect.py \
      "$BASELINE_EVIDENCE_ROOT" "$EVIDENCE_ROOT" \
      research/step4216-score-softmax-range

The published artifact-hashes.json uses relative filenames and SHA256. Raw
machine paths, input data, weights, binary proofs and verifier binaries are
kept in the internal archive. Old proofs use their original versioned verifier;
the new v27 model explicitly rejects the old v26 proof encoding.
