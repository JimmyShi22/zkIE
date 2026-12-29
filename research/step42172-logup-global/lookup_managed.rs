use std::{sync::Arc, time::Instant};
use zkie_core::{
    pcs::whir::{Backend, Commitment, Context, Opening, Parameters, ProverData, Scalar},
    protocols::{
        lookup::logup_indexed as lookup,
        opening::{OpeningBoundary, OpeningRole},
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
    let qn: usize = std::env::args()
        .nth(1)
        .unwrap_or("16".into())
        .parse()
        .unwrap();
    let tn: usize = std::env::args()
        .nth(2)
        .unwrap_or("18".into())
        .parse()
        .unwrap();
    let security = std::env::args()
        .nth(3)
        .unwrap_or("32".into())
        .parse()
        .unwrap();
    let pow = if security == 32 { 10 } else { 17 };
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(64)
            .build()
            .unwrap(),
    );
    let mk = |n| {
        let mut b = Backend::new(Parameters {
            version: 1,
            num_variables: n,
            security_bits: security,
            pow_bits: pow,
        })
        .unwrap();
        b.set_execution_pool(pool.clone());
        b
    };
    let qb = mk(qn);
    let tb = mk(tn);
    let valid = (1usize << tn) * 3 / 4;
    let endpoint = valid - 1;
    let table: Vec<_> = (0..1usize << tn)
        .map(|i| Scalar::new(if i < valid { (i * 3 + 7) as u64 } else { 0 }))
        .collect();
    let indices: Vec<_> = (0..1usize << qn).map(|i| i * 17 % valid).collect();
    let values: Vec<_> = indices.iter().map(|&i| table[i]).collect();
    let index: Vec<_> = indices.iter().map(|&i| Scalar::new(i as u64)).collect();
    let flags: Vec<_> = indices
        .iter()
        .map(|&i| Scalar::new(u64::from(i == endpoint)))
        .collect();
    let (ir, id) = qb.commit(&index, &mut qb.context()).unwrap();
    let (vr, vd) = qb.commit(&values, &mut qb.context()).unwrap();
    let (tr, td) = tb.commit(&table, &mut tb.context()).unwrap();
    let (fr, fd) = qb.commit(&flags, &mut qb.context()).unwrap();
    let roots = lookup::Roots {
        index: ir,
        value: vr,
        table: tr,
    };
    let data = lookup::Data {
        index: id,
        value: vd,
        table: td,
    };
    let tag = lookup::TaggedWitness {
        statement: lookup::TaggedStatement {
            flag: &fr,
            valid_length: valid,
            endpoint,
        },
        flag_data: &fd,
        flag_values: &flags,
    };
    let config = zkie_engine::pcs::PcsConfig {
        max_stacked_variables: if security == 32 { 20 } else { 23 },
    };
    let pcs =
        zkie_engine::pcs::PcsEngine::with_config(b"component-session".to_vec(), config).unwrap();
    let scope = pcs.enter();
    let t = Instant::now();
    let p = lookup::prove_tagged_heterogeneous(
        &Direct,
        &qb,
        &tb,
        &roots,
        &data,
        &indices,
        &values,
        &table,
        b"component-benchmark",
        &tag,
    )
    .unwrap();
    drop(scope);
    let (batches, counts) = pcs.finish_prover().unwrap();
    let prove = t.elapsed().as_secs_f64();
    let pcs =
        zkie_engine::pcs::PcsEngine::with_config(b"component-session".to_vec(), config).unwrap();
    let scope = pcs.enter();
    let t = Instant::now();
    lookup::verify_tagged_heterogeneous(
        &Direct,
        &qb,
        &tb,
        &roots,
        &p,
        b"component-benchmark",
        &tag.statement,
    )
    .unwrap();
    drop(scope);
    pcs.finish_verifier(&batches).unwrap();
    let verify = t.elapsed().as_secs_f64();
    println!(
        "batches={} claims={} immediate={}",
        counts.batches, counts.claims, counts.immediate
    );
    println!("query_variables={qn} table_variables={tn} target={security} pow={pow} prove_s={prove:.9} verify_s={verify:.9} bytes={}",bincode::serialize(&(p,batches)).unwrap().len());
}
