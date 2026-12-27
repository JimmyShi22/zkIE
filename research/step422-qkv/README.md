# GPT-2 Block 0 LN1 and fused QKV

This experiment composes deterministic LN1 with a 768-to-2304 fused linear projection. The 64-token input and native FP32 comparison are from the same GPT-2 forward capture; floating-point arrays are used only for offline evaluation. Q, K and V occupy successive 768-column segments. The fixed-point LN output, weight and bias use Q12. Weights and bias use round-to-nearest-even; projection rescaling uses mathematical floor, including negative values:

    accumulator[t,j] = sum_i H[t,i] * W[i,j]
    output[t,j] = floor(accumulator[t,j] / 4096) + bias[j]

The projection pads the inner dimension and packs output columns into three chunks. Its reductions return claims for the shared LN output; those claims are passed to the LN graph. The model binds topology, configuration, static values and commitments into its DAG identifier. The experiment proves the specified integer computation, not equivalence to native FP32.

## Reproduce the independent numerical reference

Use openai-community/gpt2 safetensors revision 607a30d783dfa663caf39e06633721c8d4cfcd7e and the captured calibration and validation NPZ files:

    python research/step422-qkv/calibrate.py --weights /path/to/model.safetensors --calibration /path/to/calibration.npz --validation /path/to/validation.npz --out /path/to/output

The script checks the weight and validation capture hashes, checks both native capture interfaces agree, independently rebuilds LN and QKV integer results, and writes source and output hashes to calibration.json. Large weights and capture data are not checked into this repository; an authorized copy is required.

## Run the model tests

Set ZKIE_QKV_DIR to the output directory above and ZKIE_QKV_PROOF to the proof file location. The real-model tests are ignored by default because they require external inputs and considerable resources. Run the verifier test in a separate process after the model test.

    cargo test --release --locked -p zkie-gpt2-124m-block --features research-test-hooks --test qkv_model real_64_qkv_model -- --ignored --exact --nocapture
    cargo test --release --locked -p zkie-gpt2-124m-block --features research-test-hooks --test qkv_model verify_saved_qkv_proof -- --ignored --exact --nocapture

The research security configuration is 32 security bits and 10 proof-of-work bits, matching the existing experiment; these measurements are not a production security claim.
