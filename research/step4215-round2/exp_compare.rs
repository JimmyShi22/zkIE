//! Same-query EXP component comparison; not a full model acceptance.
use std::{sync::Arc, time::Instant};
use zkie_core::{
    pcs::whir::{Backend, Parameters, Scalar},
    protocols::division::constant_floor::Rounding,
};
#[path = "../../crates/zkie-graph/tests/support/mod.rs"]
mod support;
use support::legacy_softmax_lookup as lookup;
fn main() {
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(16)
            .build()
            .unwrap(),
    );
    let backend = |n| {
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
    let b = backend(16);
    let old = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let old: Vec<i64> = old
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert_eq!(old.len(), 262145);
    assert!(old[..=65536].iter().all(|x| *x == 0));
    let new = old[65536..].to_vec();
    let unit = 1i64 << 37;
    let cases = [
        0,
        -1,
        -unit / 2,
        -12 * (1i64 << 51) - unit,
        -12 * (1i64 << 51),
        -12 * (1i64 << 51) + unit,
        -16 * (1i64 << 51),
        -(1i64 << 60),
        -10 * (1i64 << 51),
    ];
    let delta: Vec<i64> = (0..65536).map(|i| cases[i % cases.len()]).collect();
    zkie_core::metrics::enable(true);
    for rep in 0..3 {
        for clip in if rep % 2 == 0 { [16u8, 12] } else { [12, 16] } {
            let table = if clip == 16 { &old } else { &new };
            let tb = backend(table.len().next_power_of_two().trailing_zeros() as usize);
            let mut tv: Vec<_> = table.iter().map(|x| Scalar::new(*x as u64)).collect();
            tv.resize(1 << tb.num_variables(), Scalar::new(0));
            zkie_core::metrics::reset();
            let t = Instant::now();
            let (root, data) = tb.commit(&tv, &mut tb.context()).unwrap();
            let commit = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let (out, p, _) = lookup::prove_lookup_reusing_table_precision(
                &b,
                &tb,
                14,
                clip,
                Rounding::NearestTiesPositiveInfinity,
                15,
                &delta,
                table,
                &root,
                &data,
                b"exp-domain-comparison",
            )
            .unwrap();
            let prove = t.elapsed().as_secs_f64();
            let t = Instant::now();
            lookup::verify_lookup(
                &b,
                &tb,
                14,
                clip,
                Rounding::NearestTiesPositiveInfinity,
                &root,
                b"exp-domain-comparison",
                &p,
            )
            .unwrap();
            let verify = t.elapsed().as_secs_f64();
            for (x, y) in delta.iter().zip(out) {
                let q = (*x + unit / 2).div_euclid(unit);
                assert_eq!(y, old[(q + (16 << 14)).max(0) as usize]);
            }
            assert!(lookup::verify_lookup(
                &b,
                &tb,
                14,
                if clip == 16 { 12 } else { 16 },
                Rounding::NearestTiesPositiveInfinity,
                &root,
                b"exp-domain-comparison",
                &p
            )
            .is_err());
            println!("exp repeat={rep} clip={clip} items={} domain={} commit={commit:.9} prove={prove:.9} verify={verify:.9} bytes={} metrics={:?}",table.len(),tv.len(),bincode::serialized_size(&p).unwrap(),zkie_core::metrics::snapshot());
        }
    }
}
