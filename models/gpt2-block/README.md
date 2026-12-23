# Reduced GPT-2 block

This experimental integer Model implements Commit, Inference, Prove and Verify
using generic Engine and Graph components. `BlockConfig` records the supported
fixed shape; unsupported shapes are rejected. Phase implementations live under
`src/model/`. The original numeric replay remains available as `numeric`.

Run `cargo test --locked -p zkie-gpt2-block` for the model smoke test.
The full historical and end-to-end proof tests remain reproducible through
`cargo test --locked -p zkie-poc-mul --test v13_full_block_model`.
The proof and limitations are documented under `research/step41-full-block`.
