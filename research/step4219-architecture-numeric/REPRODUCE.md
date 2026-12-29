# Current entry points and historical reproduction

Historical reports and scripts use their exact recorded source commit and
fixture pins. Their commands and conclusions are not rewritten. On the current
checkout the test mapping is:

| Previous entry | Current entry |
|---|---|
| `--test causal_softmax_model real_60_independent_bucket_model` | `--test full_block_model full_block::lifecycle::real_independent_bucket_model` |
| `--test causal_softmax_model independent_bucket_saved_proof_verifier` | `--test full_block_model full_block::replay::independent_bucket_saved_proof_verifier` |
| Other whole-Block contract tests in that target | `--test full_block_model full_block::contracts::<same test name>` |
| Earlier Softmax-stage tests in that target | `--test legacy_softmax_model <same test name>` |

All 21 original tests retain their bodies, assertions and explicit ignored
status. The actual length is selected by `ZKIE_BLOCK_LENGTH`; the formal test
name no longer implies that a 500-token run has only 60 tokens.

Use `research/common/run_block.sh model|replay` with the existing authorized
fixture environment, proof/publication destinations and source-pinned weights.
The helper does not request resources or choose numeric/security parameters.
It must run only under a manager-approved lease. Preserve the old archive and
use separate new output paths; replay old v39 files read-only with the current
verifier before claiming compatibility.

Research integer kernels now live in `research/common/numeric.py`.
`step4216-single-block/kernels.py` keeps the old import path as a forwarding
shim. Historical hashes still refer to their pinned source; new experiments
record the shared file hash. Research is not imported into production modules.
