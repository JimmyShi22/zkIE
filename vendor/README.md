# PCS dependency isolation

`p3-merkle-tree` and `p3-pcs-rayon` originate from Plonky3 0.7.0 (upstream revision `fb9382687f8f62f4478e1757bbdcea9036d75f51`), licensed MIT OR Apache-2.0. The latter is a renamed copy of `p3-maybe-rayon`; the Merkle dependency alone enables its parallel feature. This prevents Cargo feature unification from enabling Rayon in Plonky3 Sumcheck. The upstream algorithms are unchanged.
