# Fixed-Q8 full block: measured result

The experimental block uses sequence length 3, hidden width 4, two heads and
MLP width 16. Inputs and weights are generated integers; main tensors use Q8.
The proof backend uses research parameters (32-bit security, 10 proof-of-work
bits), not production security parameters.

The final Model run used the graph with explicit static DataNodes for EXP and
GELU lookup tables. It completed Commit, Inference, Prove, and Verify on the
same Model, reused the request-bound integer witness, serialized the proof,
verified the deserialized proof and passed all negative assertions in the test.
The four individual timings below come from one isolated successful run and
exclude compilation. Commit timing also includes Model construction; Inference
includes request-key/context lookup. The peak is for the entire test process, including
serialization, repeat verification and negative tests.

| Phase or metric | Result |
| --- | ---: |
| Commit | 117.733 ms |
| Inference | 184.885 ms |
| Prove | 397.226 s |
| Verify | 47.652 s |
| Serialized proof | 63,471,114 bytes |
| Whole-test peak RSS | 591,588 KiB |
| Whole test including negative cases | 571.87 s |
| Separate-process saved-proof verification | 47.531 s |

The saved-proof verifier is a new process using the same verifier code, not an
independently implemented proof system. It reconstructs static commitments and
takes an explicitly supplied approved ProofDAGId; it does not run inference.
The independent Python integer replay is separately implemented and matched
all 520 stage vectors from 20 seeds with both generated and independent
inputs. Its numeric agreement does not prove anything about the proof system.

The whole-model test rejects a wrong approved identity, static commitment,
public input or output, proof identity, omitted or substituted proof item,
substituted intermediate commitment, and swapped valid terminal openings.
Targeted graph tests cover shared inputs, multiple queries, virtual nodes,
merging, edge order and a uniform-Boolean guarded inactive branch. The linked
lookup test independently exercises the explicit table ports and rejects a
wrong table root and altered table data.

The final locked offline regression passed 114 core, graph and Engine tests
and 50 model-package tests, with no failures or ignored tests. Two long tests
were filtered from the model-package regression: the complete Model test was
run separately as measured above, while the separate whole-graph proof test
was not repeated after linking table DataNodes. The earlier whole-graph proof
and its version are retained as historical evidence. The merged and unmerged
packed Softmax graph cases both passed in the final model-package regression.

The node and stage manifests plus per-node timings are in final-model.txt.
They contain 244 graph nodes, 14 named stage slots, 24 static-commit
timings, and 244 timings each for Inference, Prove and Verify.
The proof and statement are retained in the authorized test environment:

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| proof | 63,471,114 | `6529b4125a4a70d345dfaea20db3f4d3fad5cfc93e38fb6e8783f60e9e6c0933` |
| statement | 2,216 | `e102c2e4ff50782bfb948d69daba17000137d31346664e3253e0377488e58525` |

ProofDAGId: `4f0a2113d4c86f6012f097a94b7ce1b6890afeab87ed63476688f1a31a82d2e1`.

The first attempt to launch the final measurement used an unavailable
`/usr/bin/time` and did not run a test. The successful measurement used
Python's child-process resource accounting. Earlier whole-model attempts,
including a failed malformed-opening test fixture, remain in CHECKPOINT.md
and the preserved logs.

The centered 2^60 interval envelope depends on enforced nonlinear component
bounds. The syntactic public input range is not a guarantee that every input
satisfies those narrower domains. Inactive edges are demonstrated for a
uniform Boolean guard, not arbitrary dynamic conditionals. Claim routing and
merging are limited to the reviewed relation types. The serialized inner graph
proof is near its 64 MiB limit. These experiments do not establish production
security, FP32 equivalence, or real GPT-2 model-size performance. Step 4.2 and
precision optimization were not performed.

Reproduce with a locked offline toolchain and adequate resources. Set
`ZKIE_RESEARCH_PROOF_PATH` to retain a proof and statement. Build the
`v13_full_block_model` test binary, then run
`python3 research/step41-full-block/measure_model.py TEST_BINARY`.
For separate-process verification, build the `step41_verify_saved` example
and supply PROOF_PATH, seed 7, and the independently approved ProofDAGId.
Use the commands in CHECKPOINT.md for integer replay and graph tests.
