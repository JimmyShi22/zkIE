# Step 4.2.8.3 structural cleanup

Base: `5d5eee967a823509fed68f55c60ea8ef6da60b63`.
Keep the A integer calculations, all frozen numeric and graph identities,
transcript labels, serialized proof formats and claim closure unchanged.

1. Inventory operator files and their actual users. Put reusable Graph
   commitment/opening adapters in their proper shared boundary; keep
   operator-specific relations beside their operator and retain every live
   LayerNorm range path. Separate history from production only after usage
   checks, preserving working regression tests.
2. Move generic floor-rescaling relations into Rescale, and pull reusable
   floor-claim execution and graph assembly to Graph/Engine as appropriate.
   Keep LayerNorm and Rescale distinct. Relocate model graph utilities and
   model instance/topology assembly to their owners; split cohesive compute,
   prove, verify and test code where it genuinely improves ownership.
3. Update architecture documentation, tree inventory and the existing v1.5
   design Gist. Keep history and the official model entry.
4. Run targeted tests then one final real 60-token model, independent
   verifier, old saved proof against the new verifier, integer reference,
   complete ordinary Workspace regression, Release build and fmt. Compare
   identity, proof structure, counters and timings to the saved baseline.
   Record precise source version, logs, evidence hashes and limitations.

Status: structural implementation and final regression completed on source `ffef404db63164a73b7d45b04a49c3b34c1160c6`; see REPORT.md. Baseline proof and fixture hashes are retained in evidence/manifest.json.
