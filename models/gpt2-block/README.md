# Reduced GPT-2 block

This experimental integer Model implements Commit, Inference, Prove and Verify
using generic Engine and Graph components. `BlockConfig` records the supported
fixed shape; unsupported shapes are rejected. Phase implementations live under
`src/model/`. The original numeric replay remains available as `numeric`.

Run `cargo test --locked -p zkie-gpt2-block` for the complete model tests, including end-to-end proof acceptance. The
historical `poc-mul --test v13_full_block_model` entry remains available.
The independent-process saved-proof verifier is the
`gpt2_step41_verify_saved` example in this crate.
The proof and limitations are documented under `research/step41-full-block`.
