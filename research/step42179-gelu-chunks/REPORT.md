# Step 4.2.17.9 — GELU Chunk Range

Source: `c17fb2fc5003ede951937fc5e65908fbbcb23be7`; baseline `0aacac39`. This is the first-stage component delivery. The combined final Model/Workspace acceptance follows Step 4.2.17.10; this report does not claim it has already passed.

## Implementation

GELU's frozen instance selects Core's existing Bit or 16-bit Chunk Range composition. The exact intervals, integer compute, table, cutoff, signed offset, and all existing relations are unchanged. The 32-bit signed quotient uses a low 16-bit lookup chunk and authenticated high 16-bit Bit Tensor; bit15 of that top chunk is the original sign bit31. The existing bit-slice and ReLU relation reuse it. The 12-bit remainder, two 15-bit Index bounds (including the negative offset upper-bound encoding), and 32-bit tail use exact chunk reconstruction. Partial chunks retain their exact valid prefix. No range interval is enlarged.

Core `range/strategy.rs` selects existing implementations; constant_floor's shared-range variant composes them. Graph retains GELU's relations; Models freeze the selection in the serialized config and NodeConfig. The model wire prefix is v37, rejecting v36 at the formal entry. Old proof replay requires its pinned source; no compatibility fallback was introduced. Global registration, one dynamic seal and layout dictionary remain in use. The table is shared within a request by its identified public table source; this is not a new publication-level cache.

## Real T512 component comparison

Same saved Block0 c_fc Q24 tensor, all three 512×1024 feature chunks, actual Graph GELU entry, WHIR90/PoW17, CPU0–63/PCS64, cap26, serial other computation. Static GELU table creation is outside the component timer; range-table registration, preparation, seal, relations and final opening are inside it. These are component costs, not full Block costs.

| Metric | Bit | Chunk/mixed |
|---|---:|---:|
| Prepare s | 3.544183 | 1.194156 |
| Dynamic seal s | 11.999500 | 3.911716 |
| Relations s | 24.547894 | 6.058832 |
| Batch opening s | 22.309018 | 7.527079 |
| Prove s | 62.400625 | 18.691826 |
| Verify s | .383147 | .249277 |
| Serialized component bytes | 885,928 | 533,754 |
| Dynamic native field slots | 177,831,936 | 57,966,592 |
| Dynamic logical polynomials | 186 | 106 |
| Dynamic physical commitments | 3 | 1 |
| Total physical openings | 4 | 2 |
| Peak RSS KiB | 7,982,280 | 3,659,312 |

Actual native reduction: 119,865,344 slots (67.4%); component Prove reduction 43.708799s. Do not add this to whole-model timings: global grouping differs. Detailed individual column timings and memory are in `results/components.csv`. Initial index/remainder/sign runs overlapped a compiler and are excluded; `clean-*` runs are the serial comparison. The tail pair ran before that build. All comparisons are single samples, not confidence intervals.

## Validation and provenance

- Existing GELU boundary and functional tests: four passed. The roundtrip test now executes both strategies with all original assertions, plus cross-strategy rejection. It covers signed ties/cutoff, wrong output/request, sign/index/tail roots, missing affine relation, serialization and downstream claims.
- Workspace all-features Release test-target compilation passed. This is compilation, not a claim that Workspace tests have yet run.
- Component prover/verifier and final PCS batch verification passed for both strategies and all recorded column cases. Complete Block integer/reference/padding and saved-proof replay remain the combined final gate.
- A research driver initially failed to compile because Evaluation is not serializable; its byte accounting now serializes transmitted proofs, not locally returned claims. Original error log is retained. No production check was weakened.
- Internal evidence: `/data/zkie/zkie-step42179-evidence`, including `gelu-0/16.log,json,exit`, `gelu-tests2.log`, `targets.log`, individual column logs and input source hash. Raw input, weights and witness arrays are not committed. Public log hashes are in `results/log-checksums.json`.

Reproduce with the recorded fixture paths: `cargo run --release --locked --offline -p zkie-engine --features research-benchmarks --example step42179_gelu -- <fc-q24.i64le> <correction-table.i64le> 0` and then `16`, under CPU0–63 and the leased resources. The generic column driver is `step42179_gelu_ranges <i64le> <width> <0-or-16> <minimum> [retain]`.

Architecture checked against Gist revision `652088e0d25cb87623e2688a5bf69d307acbcc7f`, workspace/development guide and directory list before work and submission. New general code belongs to Core; research drivers are Cargo examples behind research-benchmarks. No new architecture norm or Gist edit. Prior human binding Review remains pending; functional tests are not a security audit. Draft PR, no merge.

## Later combined acceptance

Step .10 completed the final combined Model/Workspace gate on source b0ea8b43.
See [the combined report](../step421710-range-rollout/REPORT.md). The component
results and acceptance limits above describe this stage's original delivery;
they are not replaced by an inferred standalone full-model .9 measurement.
