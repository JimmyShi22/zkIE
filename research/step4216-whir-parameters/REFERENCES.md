# Configuration references (not security-equivalence claims)

* zkIE main, pinned commit
  [4488b8811ccdbdcbe14211f4bf4a5b4443b9864c](https://github.com/trustless-ai/zkIE/blob/4488b8811ccdbdcbe14211f4bf4a5b4443b9864c/crates/zkie-ops/src/compose.rs#L2489):
  boundary PCS construction explicitly passes 90 and 17. Other construction
  paths in main use other settings; this comparison does not copy them.
* Official Plonky3 source matching the installed p3-whir 0.7.0 package:
  [WHIR benchmark at fb9382687f8f62f4478e1757bbdcea9036d75f51](https://github.com/Plonky3/Plonky3/blob/fb9382687f8f62f4478e1757bbdcea9036d75f51/whir/benches/whir_pcs.rs):
  SECURITY_LEVEL=128 and pow_bits=20. The official file and the local package
  benchmark are byte-identical, SHA256
  59e1c9f21291dde6bae068559753d8768afcace853851087d7023a5b01f1d2b6.
  That benchmark uses KoalaBear/quintic extension and folding factor 4;
  this branch retains its existing Goldilocks/quadratic extension and folding
  factor 5. Only the requested two configuration values are compared.
* Existing branch backend: crates/zkie-core/src/pcs/whir.rs, p3-whir=0.7.0
  pinned by Cargo.lock. No backend, field, folding, protocol or operator
  replacement is part of this experiment.

A requested WHIR configuration, successful library initialization, and a
successful model verification are distinct facts. None measures or certifies
the actual security of the complete proof system.
