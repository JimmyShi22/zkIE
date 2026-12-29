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
    let path = Path::new(&args[1]);
    let width: u8 = args[2].parse().unwrap();
    let bits: u8 = args[3].parse().unwrap();
    let min: i64 = args[4].parse().unwrap();
    let retain = args.get(5).is_some_and(|s| s == "retain");
    let x = read(path);
    let n = x.len().trailing_zeros() as usize;
    assert_eq!(x.len(), 1usize << n);
    range::check_values(&x, min, width).unwrap();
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
    let binding = format!("step42179/{width}/{bits}/{min}/{retain}").into_bytes();
    let pcs = PcsEngine::with_config(binding.clone(), config).unwrap();
    let c = range::chunked::Config {
        minimum: min,
        width,
        chunk_bits: bits,
        retain_top_bits: retain,
    };
    let f: Vec<_> = x.iter().copied().map(range::signed).collect();
    zkie_core::metrics::enable(true);
    zkie_core::metrics::reset();
    let start = Instant::now();
    let scope = pcs.enter();
    b.register_ready(b"input", &[f]).unwrap();
    if bits == 0 {
        range::register_prepared_bits(&b, b"input", 0, &x, min, width).unwrap();
    } else {
        range::chunked::register(&b, c, &x, &binding).unwrap();
    }
    drop(scope);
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
    let physical: usize = manifest
        .iter()
        .map(|g| 1usize << zkie_core::pcs::whir::batch::variables(g.group.root.shapes()).unwrap())
        .sum();
    let t = Instant::now();
    let scope = pcs.enter();
    let (root, data) = pcs.registered_views(b"input", 1).unwrap().pop().unwrap();
    let mut bp = None;
    let mut cp = None;
    if bits == 0 {
        bp = Some(range::prove_bound(&Direct, &b, &root, data, &x, min, width, &binding).unwrap());
    } else {
        cp = Some(
            range::chunked::prove(&Direct, &b, c, &root, &data, &x, &binding)
                .unwrap()
                .0,
        );
    }
    drop(scope);
    let relation = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let (batches, counts) = pcs.finish_prover().unwrap();
    let opening = t.elapsed().as_secs_f64();
    let prove = start.elapsed().as_secs_f64();
    let bytes = layout::encode(&(&manifest, &root, &bp, &cp, &batches))
        .unwrap()
        .len();
    let metrics = zkie_core::metrics::snapshot();
    let scopes = zkie_core::metrics::scoped_snapshot();
    let t = Instant::now();
    let verifier = PcsEngine::with_config(binding.clone(), config).unwrap();
    verifier.install_manifest(&manifest).unwrap();
    let scope = verifier.enter();
    if let Some(p) = &bp {
        range::verify_bound(&Direct, &b, &root, min, width, p, &binding).unwrap();
    }
    if let Some(p) = &cp {
        range::chunked::verify(&Direct, &b, c, &root, p, &binding).unwrap();
    }
    drop(scope);
    verifier.finish_verifier(&batches).unwrap();
    println!("component width={width} bits={bits} retain={retain} variables={n} prepare={prepare:.9} seal={seal:.9} relation={relation:.9} opening={opening:.9} prove={prove:.9} verify={:.9} bytes={bytes} native={native} physical={physical} metrics={metrics:?} counts={counts:?} scopes={scopes:?}",t.elapsed().as_secs_f64());
}
