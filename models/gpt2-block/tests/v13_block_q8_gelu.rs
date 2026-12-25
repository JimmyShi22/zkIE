use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_gpt2_block::numeric::run;
use zkie_graph::node::op_node::gelu::relation::{self as gelu, Data, Statement};
fn signed(x: i64) -> Scalar {
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}
#[test]
fn actual_generated_rows_match() {
    for seed in 0..100 {
        let tr = run(seed).unwrap();
        let x = &tr.stages.iter().find(|v| v.0 == "expansion").unwrap().1;
        let y = &tr.stages.iter().find(|v| v.0 == "gelu").unwrap().1;
        let mut xs: Vec<_> = x.iter().flatten().map(|&v| v as i64).collect();
        let ys: Vec<_> = y.iter().flatten().map(|&v| v as i64).collect();
        xs.resize(256, 0);
        let w = gelu::prepare(&xs).unwrap();
        assert_eq!(&w.output[..ys.len()], ys);
    }
}
#[test]
fn actual_rows_component_roundtrip() {
    let tr = run(7).unwrap();
    let x = &tr.stages.iter().find(|v| v.0 == "expansion").unwrap().1;
    let mut xs: Vec<_> = x.iter().flatten().map(|&v| v as i64).collect();
    xs.resize(256, 0);
    let w = gelu::prepare(&xs).unwrap();
    let (a, c) = gelu::tables();
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let commit = |v: &[i64]| {
        b.commit(
            &v.iter().map(|&x| signed(x)).collect::<Vec<_>>(),
            &mut b.context(),
        )
        .unwrap()
    };
    let (xr, xd) = commit(&xs);
    let (yr, yd) = commit(&w.output);
    let (ar, ad) = commit(&a);
    let (br, bd) = commit(&c);
    let s = Statement {
        x: xr,
        y: yr,
        table_a: ar,
        table_b: br,
    };
    let d = Data {
        x: xd,
        y: yd,
        table_a: ad,
        table_b: bd,
    };
    let proof = gelu::prove(&b, &s, &d, &xs, &w).unwrap();
    gelu::verify(&b, &s, &proof).unwrap();
}

mod support;
