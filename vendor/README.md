# PCS dependency isolation

`p3-merkle-tree` and `p3-pcs-rayon` originate from Plonky3 0.7.0 (upstream revision `fb9382687f8f62f4478e1757bbdcea9036d75f51`), licensed MIT OR Apache-2.0. The latter is a renamed copy of `p3-maybe-rayon`; the Merkle dependency alone enables its parallel feature. This prevents Cargo feature unification from enabling Rayon in Plonky3 Sumcheck. The upstream algorithms are unchanged.

Step 4.2.17.4 also vendors the identical p3-challenger0.7.0 source from the same revision. Its manifest alone points p3-maybe-rayon to the existing isolated p3-pcs-rayon package with parallel enabled. Native Grinding uses the already-installed Engine PCS pool. The upstream challenger/verification algorithms are byte-identical; registry p3-maybe-rayon remains serial for Sumcheck and other consumers. Licenses remain in this directory. Core adds only a delegating measurement wrapper, no search implementation.
