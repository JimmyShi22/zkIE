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
    use zkie_core::protocols::{
        division::{clipped_rescale as old, clipped_rescale::wide},
        tensor::{axis_map::AxisMap, bounded_signed_limb as limb},
    };
    let nv: usize = std::env::var("COMPARE_VARIABLES")
        .ok()
        .map(|s| s.parse().unwrap())
        .unwrap_or(16);
    let row_bits: usize = std::env::var("COMPARE_ROW_BITS")
        .ok()
        .map(|s| s.parse().unwrap())
        .unwrap_or(10);
    assert!(nv > row_bits);
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(16)
            .build()
            .unwrap(),
    );
    let mk = |n| {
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
    let rows = mk(row_bits);
    let tensor = mk(nv);
    let row_values = vec![0i64; 1 << row_bits];
    let feature_bits = nv - row_bits;
    let a = 1i64 << 37;
    let h = a / 2;
    let cutoff = 12i64 << 14;
    let scores = (0..1usize << nv)
        .map(|i| {
            [
                0,
                -1,
                -h,
                -h - 1,
                -a * cutoff,
                -a * cutoff - h,
                -(1i64 << 60),
                -(3 * a),
            ][i % 8]
        })
        .collect::<Vec<_>>();
    let wc = wide::Config {
        bound_bits: 62,
        extra: 1 << 55,
        shift: 37,
        cutoff,
        range_chunk_bits: 0,
    };
    let ow = old::compute(
        old::Config {
            shift: 37,
            offset: h,
            cutoff,
            input_bits: 62,
        },
        &scores,
    )
    .unwrap();
    let ww = wide::compute(wc, &scores, &row_values, |i| i >> feature_bits).unwrap();
    assert_eq!(ow.index, ww.index);
    let lw = limb::compute(
        limb::Config {
            limb_bits: 62,
            extra: 1 << 55,
        },
        &row_values,
    )
    .unwrap();
    let (row_root, row_data) = rows
        .commit(
            &row_values
                .iter()
                .copied()
                .map(range::signed)
                .collect::<Vec<_>>(),
            &mut rows.context(),
        )
        .unwrap();
    let (lr, ld) = limb::commit(&rows, &lw).unwrap();
    let map = AxisMap::new(nv, (feature_bits..nv).collect()).unwrap();
    zkie_core::metrics::enable(true);
    for variant in ["old-clip-only", "wide-with-row-and-source-claim"] {
        zkie_core::metrics::reset();
        let start = Instant::now();
        if variant == "old-clip-only" {
            let c = old::Config {
                shift: 37,
                offset: h,
                cutoff,
                input_bits: 62,
            };
            let (r, d) = old::commit(&tensor, &ow).unwrap();
            let p = old::prove(&Direct, &tensor, c, &r, &d, &ow, b"component").unwrap();
            let seconds = start.elapsed().as_secs_f64();
            let v = Instant::now();
            old::verify(&Direct, &tensor, c, &r, &p, b"component").unwrap();
            println!("variant={variant} variables={nv} row_variables={row_bits} prove_and_commit={seconds:.9} verify={:.9} bytes={} metrics={:?}",v.elapsed().as_secs_f64(),bincode::serialized_size(&(r,p)).unwrap(),zkie_core::metrics::snapshot());
        } else {
            let (r, d) = wide::commit(&tensor, &ww).unwrap();
            let (p, claim) = wide::prove(
                &Direct,
                &rows,
                &tensor,
                &map,
                wc,
                &row_root,
                &row_data,
                &lw,
                &lr,
                &ld,
                &r,
                &d,
                &ww,
                b"component",
            )
            .unwrap();
            let seconds = start.elapsed().as_secs_f64();
            let v = Instant::now();
            assert_eq!(
                claim,
                wide::verify_unchecked_for_research(
                    &Direct,
                    &rows,
                    &tensor,
                    &map,
                    wc,
                    &row_root,
                    &lr,
                    &r,
                    &p,
                    b"component"
                )
                .unwrap()
            );
            println!("variant={variant} variables={nv} row_variables={row_bits} prove_and_commit={seconds:.9} verify={:.9} bytes={} metrics={:?}",v.elapsed().as_secs_f64(),bincode::serialized_size(&(&r,&lr,&p)).unwrap(),zkie_core::metrics::snapshot());
        }
    }
}
