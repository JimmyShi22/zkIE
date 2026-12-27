# Step 4.2.4.1 plan

1. Restrict parallel work to PCS internals, reuse one configurable resource pool, and keep all other execution serial. Preserve proof semantics, format, DAG identity and precision. Run focused tests and real 64-token Q14/Q20 release model acceptance, including saved-proof verification and negative checks. Record PCS timings, calls, resource use and proof size, then commit this stage.
2. Reorganize tensor protocols, graph operators, execution resources and model configuration under their owning layers, without changing behavior. Repeat the same model acceptance and compare the serial baseline, stage 1 and stage 2. Compile debug and release workspace test targets, document results and commit separately.

The research configuration remains 32-bit security and 10-bit proof of work. Do not extend the model or change the Softmax algorithm. Record every unverified item explicitly.

Stage 1 is recorded in [STAGE1.md](STAGE1.md). Stage 2 moves existing code without changing the protocol and repeats the same 64-token acceptance; see RESULTS.md for the completed comparison.
