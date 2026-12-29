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
    use sha2::{Digest, Sha256};
    use zkie_graph::node::op_node::gelu::tensor as gelu;
    let args: Vec<_> = std::env::args().collect();
    let bits = args[3].parse::<u8>().unwrap();
    let source = read(Path::new(&args[1]));
    assert_eq!(source.len(), 512 * 3072);
    let table = read(Path::new(&args[2]));
    let mut h = Sha256::new();
    for v in &table {
        h.update(v.to_le_bytes());
    }
    let c = gelu::Config {
        rounding:
            zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,
        variant: gelu::Variant::ReluEvenCorrectionV3,
        source_fraction_bits: 24,
        input_fraction_bits: 12,
        output_fraction_bits: 14,
        cutoff: 5,
        input_abs_bound: 1378585286400,
        range_strategy: if bits == 0 {
            range::strategy::Strategy::Bits
        } else {
            range::strategy::Strategy::Chunks16
        },
        table_sha256: h.finalize().into(),
    };
    let resources = ExecutionResources::new(64).unwrap();
    let mut b = Backend::new(Parameters {
        version: 1,
        num_variables: 19,
        security_bits: 90,
        pow_bits: 17,
    })
    .unwrap();
    b.set_execution_pool(resources.pool());
    let tb = b.with_num_variables(c.table_variables()).unwrap();
    let static_table = gelu::commit_table(&tb, c, &table).unwrap();
    let xs: Vec<Vec<i64>> = (0..3)
        .map(|i| {
            (0..512)
                .flat_map(|r| {
                    source[r * 3072 + i * 1024..r * 3072 + (i + 1) * 1024]
                        .iter()
                        .copied()
                })
                .collect()
        })
        .collect();
    let traces: Vec<_> = xs
        .iter()
        .map(|x| gelu::compute(c, x, &table).unwrap())
        .collect();
    let bindings: Vec<_> = (0..3)
        .map(|i| format!("stage42179-gelu/{bits}/{i}").into_bytes())
        .collect();
    let pcs = PcsEngine::with_config(
        b"stage42179-gelu".to_vec(),
        PcsConfig {
            max_stacked_variables: 26,
        },
    )
    .unwrap();
    zkie_core::metrics::enable(true);
    zkie_core::metrics::reset();
    let start = Instant::now();
    let guard = pcs.enter();
    for (w, bind) in traces.iter().zip(&bindings) {
        gelu::collect_witnesses(&b, &tb, c, w, bind).unwrap();
    }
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
    let logical: usize = manifest.iter().map(|g| g.group.root.shapes().len()).sum();
    let t = Instant::now();
    let guard = pcs.enter();
    let proofs: Vec<_> = traces
        .iter()
        .zip(&bindings)
        .map(|(w, bind)| gelu::prove(&b, &tb, c, &table, &static_table, w, bind).unwrap())
        .collect();
    drop(guard);
    let relation = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let (batches, counts) = pcs.finish_prover().unwrap();
    let opening = t.elapsed().as_secs_f64();
    let prove = start.elapsed().as_secs_f64();
    let bytes = layout::encode(&(
        &manifest,
        &proofs.iter().map(|(p, _)| p).collect::<Vec<_>>(),
        &batches,
    ))
    .unwrap()
    .len();
    let metrics = zkie_core::metrics::snapshot();
    let scopes = zkie_core::metrics::scoped_snapshot();
    let t = Instant::now();
    let verifier = PcsEngine::with_config(
        b"stage42179-gelu".to_vec(),
        PcsConfig {
            max_stacked_variables: 26,
        },
    )
    .unwrap();
    verifier.install_manifest(&manifest).unwrap();
    let guard = verifier.enter();
    for (((p, claim), w), bind) in proofs.iter().zip(&traces).zip(&bindings) {
        assert_eq!(
            *claim,
            gelu::verify(&b, &tb, c, &static_table.root, &w.output, bind, p).unwrap()
        );
    }
    drop(guard);
    verifier.finish_verifier(&batches).unwrap();
    println!("gelu bits={bits} prepare={prepare:.9} seal={seal:.9} relation={relation:.9} opening={opening:.9} prove={prove:.9} verify={:.9} bytes={bytes} native={native} logical={logical} metrics={metrics:?} counts={counts:?} scopes={scopes:?}",t.elapsed().as_secs_f64());
}
