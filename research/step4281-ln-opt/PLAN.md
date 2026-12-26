# Step 4.2.8.1: reciprocal LayerNorm optimization

Baseline: 52f8f7f4a5b3df3087473b2f6b1f1ef0bd06f431. Keep A as default,
retain B history and the D Q19 baseline. Freeze numerical semantics and the
research security parameters. Each proposed change must retain integer bounds,
source authentication, transcript binding and claim closure.

1. Inventory LN1/LN2 source commitments, range bit tensors, openings and
   multi-consumer graph boundaries. Identify proven reuse opportunities and
   distinguish virtual claims from host-side witness reuse.
2. Implement generic claim reductions and bit-witness sharing where the
   existing graph can bind every consumer. Keep necessary commitments explicit;
   do not replace integer obligations with sample bounds.
3. Configure LN2 reciprocal fraction Q12 independently of the retained Q19
   instance. Derive shifts and capacity from the frozen configuration and
   verify exact deterministic integer computation and rejection paths.
4. Run focused checks during development, then a final-source 60-token real
   model C/I/P/V, independent process verification, integer/FP32 reference,
   negative controls and applicable workspace regression. Record per-relation
   PCS/range counts, elapsed times and RSS, with the 52f8f7f4 baseline.
5. Record tested source/tree, limitations and evidence hashes, retain all old
   results, release the coordinator allocation, and fast-forward the existing PR.
