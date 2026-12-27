# Step 4.2.1 module ownership completion

Baseline `6ca80c75ae55d98078d63344e08c8a7d26217520`; architecture revision `5825499fd521e6a5110196c4ebed86bf61bc8290`.

1. Audit module ownership, the proof-related adapters and dependency direction. Keep protocol, execution, arithmetic and verification behavior unchanged.
2. Replace cross-directory path loading with ordinary owned Rust modules; move graph primitives and node adapters to their owning modules. Split graph primitives by responsibility and name the operator and model explicitly.
3. Separate graph-independent mathematics where the existing interfaces allow a pure move; document cases requiring a protocol or execution redesign instead of changing behavior.
4. Format, compile all Debug and Release test targets, run directly affected tests and verify the same saved 64-token Q12 proof in an independent process. Record exact logs, proof digest and DAG identity. No historical long regression or 64-token proof generation.
5. Update the workspace inventory and development guidance; deliver a normal fast-forward PR update after testing and release the machine allocation.

Result: [RESULTS.md](RESULTS.md) records the final source checks, independent original-proof verification and the Graph/Engine and proof-adapter boundaries deferred because they require interface redesign.
