# Step 4.2.16 PCS resources and WHIR parameter preflight

Baseline: `ddab969e207062d87011fe5e9673e61299f626d8`. Pending human review of Natural Score remains open.

This experiment keeps the 32/10, 90/17 and 128-bit backend targets distinct from any claim about the security of the complete proof system. It does not change proof mathematics, numerical configuration or transcript labels. The model's resource configuration defaults to 64 shared PCS workers and remains configurable.

The actual backend constructor was checked for variable counts 6 through 22, including the previously audited T64 (6–20) and T512 (8–22) domains. 32/10 and 90/17 were accepted. 128/32 was rejected at 15 variables (required 33); 20 variables required 42 and 22 required 51. The minimum tested common budget is 128/51; 128/42 covers the T64 domain audit only. These are constructor checks, not completed proofs.

A real 14-variable Opening with 64 pool workers took 0.00695 s at 32/10 and 0.07608 s at 90/17. Both 128/42 and 128/51 openings exceeded a 60 s bound (terminated at the explicit timeout); their total runtimes are unknown. The process used about one CPU core while the 64-worker pool existed. These single-domain observations cannot establish the cost of all domains. The high-PoW cases require resource planning; no full-model result is implied by this preflight.

Directory review: division clipped rescale and its wide/endpoint relations are grouped; obsolete Softmax lookup and requantize are test-only; 512-specific affine/product adapters share the generic adapter and keep Rows512 protocol version selection. Existing archive and protocol-version tests are retained.

Further results and the exact execution tree will be recorded after runs.
