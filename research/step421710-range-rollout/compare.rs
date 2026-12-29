//! Research composition of existing protocols; not a production replacement.
use std::{path::Path, time::Instant};
use zkie_core::{
    pcs::whir::{layout, Backend, Commitment, Context, Opening, Parameters, ProverData, Scalar},
    protocols::{
        opening::{OpeningBoundary, OpeningRole},
        range,
    },
    OpeningProver, OpeningVerifier,
};
use zkie_engine::{
    execution::resources::ExecutionResources,
    pcs::{PcsConfig, PcsEngine},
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
fn read(p: &Path) -> Vec<i64> {
    let b = std::fs::read(p).unwrap();
    assert_eq!(b.len() % 8, 0);
    b.chunks_exact(8)
        .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
        .collect()
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let x = read(Path::new(&args[1]));
    let width: u8 = args[2].parse().unwrap();
    let bits: u8 = args[3].parse().unwrap();
    let min: i64 = args[4].parse().unwrap();
    let n = x.len().trailing_zeros() as usize;
    assert_eq!(x.len(), 1usize << n);
    let strategy = if bits == 0 {
        range::strategy::Strategy::Bits
    } else {
        range::strategy::Strategy::Chunks16
    };
    let resources = ExecutionResources::new(64).unwrap();
    let mut b = Backend::new(Parameters {
        version: 1,
        num_variables: n,
        security_bits: 90,
        pow_bits: 17,
    })
    .unwrap();
    b.set_execution_pool(resources.pool());
    let config = PcsConfig {
        max_stacked_variables: 26,
    };
    let binding = format!("step421710/{width}/{bits}/{min}").into_bytes();
    let pcs = PcsEngine::with_config(binding.clone(), config).unwrap();
    zkie_core::metrics::enable(true);
    zkie_core::metrics::reset();
    let start = Instant::now();
    let guard = pcs.enter();
    strategy
        .register_virtual(&b, &x, min, width, &binding)
        .unwrap();
    drop(guard);
    let prepare = start.elapsed().as_secs_f64();
    let t = Instant::now();
    pcs.seal_registered().unwrap();
    let seal = t.elapsed().as_secs_f64();
    let manifest = pcs.manifest().unwrap();
    let native: usize = manifest
        .iter()
        .flat_map(|g| g.group.root.shapes())
        .map(|s| s.elements().unwrap())
        .sum();
    let t = Instant::now();
    let guard = pcs.enter();
    let (proof, claim) = strategy
        .prove_virtual(&Direct, &b, &x, min, width, &binding)
        .unwrap();
    drop(guard);
    let relation = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let (batches, counts) = pcs.finish_prover().unwrap();
    let opening = t.elapsed().as_secs_f64();
    let prove = start.elapsed().as_secs_f64();
    let bytes = layout::encode(&(&manifest, &proof, &batches))
        .unwrap()
        .len();
    let metrics = zkie_core::metrics::snapshot();
    let t = Instant::now();
    let verifier = PcsEngine::with_config(binding.clone(), config).unwrap();
    verifier.install_manifest(&manifest).unwrap();
    let guard = verifier.enter();
    assert_eq!(
        claim,
        strategy
            .verify_virtual(&Direct, &b, min, width, &proof, &binding)
            .unwrap()
    );
    drop(guard);
    verifier.finish_verifier(&batches).unwrap();
    let verify = t.elapsed().as_secs_f64();
    let mut values: Vec<_> = x.iter().copied().map(range::signed).collect();
    for r in &claim.point {
        for i in 0..values.len() / 2 {
            values[i] = values[2 * i] + *r * (values[2 * i + 1] - values[2 * i]);
        }
        values.truncate(values.len() / 2);
    }
    assert_eq!(claim.value, values[0]);
    println!("virtual width={width} bits={bits} variables={n} prepare={prepare:.9} seal={seal:.9} relation={relation:.9} opening={opening:.9} prove={prove:.9} verify={verify:.9} bytes={bytes} native={native} metrics={metrics:?} counts={counts:?}");
}
