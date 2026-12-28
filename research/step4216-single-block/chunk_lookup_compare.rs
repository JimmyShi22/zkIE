//! Isolated component comparison; not a model or protocol replacement.
use std::{sync::Arc, time::Instant};
use zkie_core::{
    pcs::whir::{Backend, Commitment, Context, Opening, Parameters, ProverData, Scalar},
    protocols::{
        opening::{OpeningBoundary, OpeningRole},
        range,
    },
    OpeningProver, OpeningVerifier,
};
struct Direct;
impl OpeningBoundary for Direct {
    fn open(
        &self,
        b: &Backend,
        _: OpeningRole,
        _: &Commitment,
        d: ProverData,
        p: &Vec<Scalar>,
        c: &mut Context,
    ) -> Result<(Opening, Scalar), &'static str> {
        b.prove_opening(d, p, c).map_err(|_| "open")
    }
    fn verify(
        &self,
        b: &Backend,
        _: OpeningRole,
        r: &Commitment,
        p: &Vec<Scalar>,
        v: &Scalar,
        o: &Opening,
        c: &mut Context,
    ) -> Result<(), &'static str> {
        b.verify_opening(r, p, v, o, c).map_err(|_| "verify")
    }
}

fn main() {
    use zkie_core::protocols::{arithmetic::affine, lookup::logup_indexed as lookup};
    let tokens: usize = std::env::var("ZKIE_TOKENS").unwrap().parse().unwrap();
    assert!([64, 512].contains(&tokens));
    let bytes = std::fs::read(std::env::var("ZKIE_CHUNK_INPUT").unwrap()).unwrap();
    let fc: Vec<i64> = bytes
        .chunks_exact(8)
        .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
        .collect();
    assert_eq!(fc.len(), tokens * 3072);
    let x: Vec<i64> = (0..tokens)
        .flat_map(|t| (0..1024).map(move |j| (t, j)))
        .map(|(t, j)| (fc[t * 3072 + j] + 2048).div_euclid(4096))
        .collect();
    let width: u8 = std::env::var("ZKIE_CHUNK_WIDTH")
        .unwrap_or("32".into())
        .parse()
        .unwrap();
    assert!((2..=62).contains(&width));
    let min = -(1i64 << (width - 1));
    range::check_values(&x, min, width).unwrap();
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(16)
            .build()
            .unwrap(),
    );
    let make = |n| {
        let mut b = Backend::new(Parameters {
            version: 1,
            num_variables: n,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        b.set_execution_pool(pool.clone());
        b
    };
    let b = make(x.len().trailing_zeros() as usize);
    let xf: Vec<_> = x.iter().copied().map(range::signed).collect();
    let (xr, xd) = b.commit(&xf, &mut b.context()).unwrap();
    zkie_core::metrics::enable(true);
    zkie_core::metrics::reset();
    let t = Instant::now();
    let proof = range::prove_bound(
        &Direct,
        &b,
        &xr,
        xd.clone(),
        &x,
        min,
        width,
        b"step4216-chunk-component",
    )
    .unwrap();
    let prove = t.elapsed().as_secs_f64();
    let metrics = zkie_core::metrics::snapshot();
    let t = Instant::now();
    range::verify_bound(
        &Direct,
        &b,
        &xr,
        min,
        width,
        &proof,
        b"step4216-chunk-component",
    )
    .unwrap();
    println!("sample tokens={tokens} variant=bit{width} prove={prove:.9} verify={:.9} bytes={} metrics={metrics:?}",t.elapsed().as_secs_f64(),bincode::serialized_size(&proof).unwrap());
    for chunk_bits in [8u8, 16] {
        let tb = make(chunk_bits as usize);
        let table: Vec<_> = (0..1usize << chunk_bits)
            .map(|i| Scalar::new(i as u64))
            .collect();
        let t = Instant::now();
        let (tr, td) = tb.commit(&table, &mut tb.context()).unwrap();
        let table_commit = t.elapsed().as_secs_f64();
        zkie_core::metrics::reset();
        let t = Instant::now();
        let mut roots = vec![xr.clone()];
        let mut data = vec![xd.clone()];
        let mut coefficients = vec![Scalar::new(1)];
        let mut pieces = Vec::new();
        for shift in (0..width).step_by(chunk_bits as usize) {
            let limb_bits = chunk_bits.min(width - shift);
            let mask = (1u64 << limb_bits) - 1;
            let chunk: Vec<i64> = x
                .iter()
                .map(|&v| (((v - min) as u64 >> shift) & mask) as i64)
                .collect();
            let cf: Vec<_> = chunk.iter().map(|&v| Scalar::new(v as u64)).collect();
            let (cr, cd) = b.commit(&cf, &mut b.context()).unwrap();
            // Keep the existing indexed LogUp API's legal-index precondition.
            // This deliberately measures a complete conservative composition.
            let rp = range::prove_bound(
                &Direct,
                &b,
                &cr,
                cd.clone(),
                &chunk,
                0,
                limb_bits,
                b"step4216-chunk-index",
            )
            .unwrap();
            let lr = lookup::Roots {
                index: cr.clone(),
                value: cr.clone(),
                table: tr.clone(),
            };
            let ld = lookup::Data {
                index: cd.clone(),
                value: cd.clone(),
                table: td.clone(),
            };
            let index: Vec<_> = chunk.iter().map(|&v| v as usize).collect();
            let lp = lookup::prove_heterogeneous(
                &Direct,
                &b,
                &tb,
                &lr,
                &ld,
                &index,
                &cf,
                &table,
                b"step4216-chunk-membership",
            )
            .unwrap();
            roots.push(cr.clone());
            data.push(cd);
            coefficients.push(Scalar::new(0) - Scalar::new(1u64 << shift));
            pieces.push((cr, rp, lr, lp, limb_bits));
        }
        let statement = affine::Statement {
            roots,
            coefficients,
            constant: Scalar::new(0) - range::signed(min),
        };
        let ap = affine::prove(
            &Direct,
            affine::Version::Variables(b.num_variables()),
            &b,
            &statement,
            &data,
        )
        .unwrap();
        let prove = t.elapsed().as_secs_f64();
        let metrics = zkie_core::metrics::snapshot();
        let t = Instant::now();
        for (cr, rp, lr, lp, limb_bits) in &pieces {
            range::verify_bound(&Direct, &b, cr, 0, *limb_bits, rp, b"step4216-chunk-index")
                .unwrap();
            lookup::verify_heterogeneous(&Direct, &b, &tb, lr, lp, b"step4216-chunk-membership")
                .unwrap();
        }
        affine::verify(
            &Direct,
            affine::Version::Variables(b.num_variables()),
            &b,
            &statement,
            &ap,
        )
        .unwrap();
        println!("sample tokens={tokens} width={width} variant=chunk{chunk_bits}-with-required-index-range table_commit={table_commit:.9} prove={prove:.9} verify={:.9} bytes={} metrics={metrics:?}",t.elapsed().as_secs_f64(),bincode::serialized_size(&pieces).unwrap()+bincode::serialized_size(&ap).unwrap());
    }
    println!("scope=isolated-complete-composition not-integrated no-index-precondition-removed");
}
