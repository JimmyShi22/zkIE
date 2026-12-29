# Shared offline research utilities

`numeric.py` is the independent integer reference used by the full-model census
and later numeric experiments. It retains the exact implementation extracted in
Step 4.2.18: wide arithmetic does not clip or silently wrap, static quantization
is distinct from dynamic rescaling, and production contracts are not extended by
this reference accepting a wide integer.

The historical `step4216-single-block/kernels.py` import remains a compatibility
entry point. Historical reports and recorded hashes refer to their pinned source
commits, not the relocated file. New evidence records the shared source hash.
No production Rust module imports or exports these utilities; raw fixtures,
weights and large traces stay in the authorized evidence store.
