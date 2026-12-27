# Step 4.2.11 — MLP output projection
Base: 9668636475b676a32739eccbbf12f7af5f43196c.
Only real Block0 mlp.c_proj, no second residual.
1. Derive capacity from existing A normalization relations, authenticated c_fc/c_proj parameters and GELU contracts.
2. Reuse the existing generic Linear component with explicit input contract/chunk configuration. Route output claims through GELU, keeping its half-table and RNE bit reuse.
3. Independent Q26 integer reference and same-capture native FP32 comparison.
4. Targeted checks, then frozen-source real Model and independent verification, T16/T512 Commit/Inference, Workspace runtime regression, Release/default/fmt.
5. Record source/evidence identities, fast-forward the existing PR and release resources.
Intermediate results are not final acceptance. All research security parameters remain unchanged.
