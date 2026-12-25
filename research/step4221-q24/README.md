# QKV delayed requantization

The experiment compares the natural Q24 projection output with the preserved Q12 rescaled output. Both use the same real 64-token GPT-2 capture, Q12 LN and quantized static weights, same security settings and the unified Model interface. Numerical derivation and data hashes are in [NUMERICS.md](NUMERICS.md) and [comparison.json](comparison.json).

First generate the Q24 integer reference with reference.py as described in NUMERICS.md. Place the following baseline files in the output directory: validation-X.i64le, validation-W.i64le, validation-B.i64le and validation-Y.i64le. The first three contain the same input, weights and original Q12 bias for both configurations; the last is the Q12 expected output. The reference script writes validation-Y24.i64le. Original source data and large proofs are not included in this repository.

Set ZKIE_QKV_DIR to that directory, ZKIE_QKV_OUTPUT_BITS to 12 or 24, and ZKIE_QKV_PROOF to the output proof file. Run the following separately for each setting:

    cargo test --release --locked -p zkie-gpt2-124m-block --features research-test-hooks --test qkv_model real_64_qkv_model -- --ignored --exact --nocapture
    cargo test --release --locked -p zkie-gpt2-124m-block --features research-test-hooks --test qkv_model verify_saved_qkv_proof -- --ignored --exact --nocapture

The second command starts a separate verifier process and reads the proof saved by the first. Research security is 32 bits with PoW parameter 10; this is not a production-security claim.
