//! Research-only workload; no production exports or alternate Model entry point.
use std::time::Instant;
use zkie_core::pcs::whir::{
    batch::{BatchBackend, Request, Shape},
    deferred::Runtime,
    Backend, Parameters, Scalar,
};
use zkie_engine::{
    execution::resources::ExecutionResources,
    pcs::{PcsConfig, PcsEngine},
};
fn arg(n: usize, default: usize) -> usize {
    std::env::args()
        .nth(n)
        .map(|s| s.parse().unwrap())
        .unwrap_or(default)
}
fn main() {
    let cap = arg(1, 20);
    let native = arg(2, 20);
    let security = arg(3, 32);
    let pow = arg(4, 10);
    let count = arg(5, 8);
    let mut base = Backend::new(Parameters {
        version: 1,
        num_variables: native,
        security_bits: security,
        pow_bits: pow,
    })
    .unwrap();
    base.set_execution_pool(ExecutionResources::new(64).unwrap().pool());
    match base.with_num_variables(cap) {
        Ok(b) => println!(
            "preflight cap={cap} security={security} budget={pow} required_pow={}",
            b.research_required_pow_bits()
        ),
        Err(e) => {
            println!("preflight_rejected cap={cap} security={security} budget={pow} error={e:?}");
            return;
        }
    }
    let engine = PcsEngine::with_config(
        b"local-stacking-benchmark".to_vec(),
        PcsConfig {
            max_stacked_variables: cap,
        },
    )
    .unwrap();
    let shapes = vec![
        Shape {
            variables: native,
            columns: 1
        };
        count
    ];
    let groups = engine.group_ready(&shapes).unwrap();
    let mut commit = 0.0;
    let mut open = 0.0;
    let mut verify = 0.0;
    let mut bytes = 0;
    let mut padding = 0;
    for (g, n) in groups.iter().copied().enumerate() {
        let batch = BatchBackend::new(
            &base,
            vec![
                Shape {
                    variables: native,
                    columns: 1
                };
                n
            ],
        )
        .unwrap();
        padding += (1usize << batch.num_variables()) - n * (1usize << native);
        let tables = (0..n)
            .map(|i| vec![Scalar::new((i + g + 7) as u64); 1 << native])
            .collect();
        let requests: Vec<_> = (0..n)
            .map(|i| Request {
                table: i,
                columns: vec![0],
                point: vec![Scalar::new(3); native],
                values: vec![Scalar::new((i + g + 7) as u64)],
            })
            .collect();
        let mut ctx = batch.context(b"fixed-workload").unwrap();
        let t = Instant::now();
        let (root, data) = batch.commit(tables, &mut ctx).unwrap();
        commit += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let proof = batch.open(data, &requests, &mut ctx).unwrap();
        open += t.elapsed().as_secs_f64();
        bytes += bincode::serialize(&proof).unwrap().len();
        let mut v = batch.context(b"fixed-workload").unwrap();
        batch.bind(&root, &mut v).unwrap();
        let t = Instant::now();
        batch.verify(&root, &requests, &proof, &mut v).unwrap();
        verify += t.elapsed().as_secs_f64();
        println!(
            "group cap={cap} native={native} tables={n} physical={} required_pow={} verified=true",
            batch.num_variables(),
            base.with_num_variables(batch.num_variables())
                .unwrap()
                .research_required_pow_bits()
        );
    }
    println!("result cap={cap} native={native} security={security} pow={pow} tables={count} groups={} commit={commit:.9} open={open:.9} verify={verify:.9} bytes={bytes} padding={padding}",groups.len());
}
