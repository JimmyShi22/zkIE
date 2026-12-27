# Step 4.2.4.3 — fixed tensor buckets and unified model verification

Baseline `fc8264dd8cf74e8a640097ef85480f16e437a3af`. The approved v1.5 document is the design authority. Implement in dependency order:

1. Freeze a single bucket list and its selection rules; define DataNode-owned shape, axis layout and valid-region contracts, with checked Port bindings and exhaustive selector/mask tests.
2. Parameterize the four existing tensor nodes and their layouts over the compiled bucket; keep token, feature and polynomial domains separate, including rectangular score and claim routing. Derive capacity and numerical bounds per bucket.
3. Compile a fixed graph per enabled bucket, bind the shared static set, ordered DAG IDs and selection/mask rules into one Model commitment; bind each request's L, chosen T, input, output, mask and context to its proof. Verify selection independently.
4. Test every legal selector length and mask, edge lengths and rejected requests; run all regular workspace tests and the real GPT-2 60-token / 64-bucket Model Commit, Inference, Prove, Verify, independent saved-proof verification and adversarial functional tests. Compare with baseline under identical 16-worker PCS and 32/10 research parameters. Record each bucket's actual validation and all unfinished acceptance; do not treat selector-only evidence as full proving acceptance.

No new operator or performance project is included. Preserve v1.5 layering and Model interfaces; do not relax integer constraints or security parameters.

## Review status

The fixed-bucket publication, shared static roots with verified expansion links, DataNode shape authority, request-bound valid prefix and unified Model entry have been implemented and tested to the coverage in the [experiment report](../../research/step4243-v15/REPORT.md). The real 60-row Model proof and separate-process verification passed. A full 512-capacity proof remains future work; this stage does not include Attention×V.

The all-buckets publication strategy recorded here is historical and was superseded by Step 4.2.4.4; see the current [tensor-shape architecture](../architecture/tensor-shape.md). Historical evidence remains unchanged.
