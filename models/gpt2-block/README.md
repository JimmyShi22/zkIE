# Reduced GPT-2 Block

This research Model implements Commit, Inference, Prove and Verify through
generic Engine and Graph components. Its explicitly configured node instances
currently support only the reviewed Q8 and reduced-shape configuration;
unsupported values are rejected. `numeric` provides an independent replay.

Run `cargo test --locked --offline -p zkie-gpt2-block` for its tests. The
`gpt2_step41_verify_saved` example verifies a saved proof in a new process
using an independently supplied approved graph identity. See
`research/step413-architecture` for the current acceptance record.


This crate is retained as a historical regression model. The real-input GPT-2 Block entry point is in `models/gpt2-124m-block`.
