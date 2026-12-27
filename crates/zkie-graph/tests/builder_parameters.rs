#![cfg(feature = "legacy-research")]
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_graph::{
    builder::Builder,
    plan::execution::{Phase, Program},
    plan::runtime::ComputeState,
};

fn compute(
    p: &Program<ComputeState, &'static str>,
    s: &mut ComputeState,
    phase: Phase,
) -> Result<(), &'static str> {
    for &id in p.order() {
        p.run_node(id, phase, s).map_err(|_| "dispatch")?;
    }
    Ok(())
}
#[test]
fn feature_axis_width_controls_layernorm() {
    let mut g = Builder::new();
    let x = g.terminal();
    let gamma = g.terminal();
    let beta = g.terminal();
    let count = g.terminal();
    let q = g.terminal();
    let epsilon = g.terminal();
    assert!(g
        .layernorm_with_feature_bits(x, gamma, beta, count, q, epsilon, 0)
        .is_err());
    let out = g
        .layernorm_with_feature_bits(x, gamma, beta, count, q, epsilon, 1)
        .unwrap();
    let p = g.finish(out, true).unwrap();
    let v: Vec<_> = (0..256).map(|i| Scalar::new((i & 1) * 2)).collect();
    let gm = vec![Scalar::new(256); 256];
    let zero = vec![Scalar::new(0); 256];
    let two = vec![Scalar::new(2); 256];
    let scale = vec![Scalar::new(256); 256];
    let tables = p
        .compute_from_terminals(
            &[
                (x, &v),
                (gamma, &gm),
                (beta, &zero),
                (count, &two),
                (q, &scale),
                (epsilon, &scale),
            ],
            compute,
        )
        .unwrap();
    for (i, v) in tables[&out].iter().enumerate() {
        let expected = if i & 1 == 0 {
            Scalar::new(0) - Scalar::new(16)
        } else {
            Scalar::new(16)
        };
        assert_eq!(*v, expected);
    }
}
#[test]
fn key_axis_width_controls_softmax() {
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let mut g = Builder::new();
    let x = g.terminal();
    let mask = g.terminal();
    let q = g.terminal();
    let table = g.static_terminal();
    assert!(g.softmax_with_key_bits(x, mask, q, &b, table, 0).is_err());
    let out = g.softmax_with_key_bits(x, mask, q, &b, table, 1).unwrap();
    let p = g.finish(out, true).unwrap();
    let zero = vec![Scalar::new(0); 256];
    let ones = vec![Scalar::new(1); 256];
    let scale = vec![Scalar::new(256); 256];
    let lut: Vec<_> = zkie_graph::node::op_node::exponential::relation::static_table()
        .into_iter()
        .map(Scalar::new)
        .collect();
    let tables = p
        .compute_from_terminals(
            &[(x, &zero), (mask, &ones), (q, &scale), (table, &lut)],
            compute,
        )
        .unwrap();
    assert!(tables[&out].iter().all(|v| *v == Scalar::new(128)));
}

#[test]
fn unsupported_linear_layout_returns_error() {
    let mut g = Builder::new();
    let x = g.terminal();
    let w = g.terminal();
    let b = g.terminal();
    let q = g.terminal();
    assert!(matches!(
        g.linear(x, w, b, q, 3, 2),
        Err("unsupported linear dimensions")
    ));
    assert!(matches!(
        g.linear(zkie_graph::plan::execution::Slot(9999), w, b, q, 2, 2),
        Err("unknown slot")
    ));
}

#[test]
fn invalid_primitive_layouts_return_errors_before_building() {
    let mut g = Builder::new();
    let x = g.terminal();
    let missing = zkie_graph::plan::execution::Slot(9999);
    assert!(matches!(g.sum(x, 20), Err("bit")));
    assert!(matches!(g.broadcast(x, 20, false), Err("bit")));
    assert!(matches!(
        g.permute(x, [0, 1, 2, 3, 4, 5, 6, 6]),
        Err("permutation")
    ));
    assert!(matches!(
        g.permute(x, [0, 1, 2, 3, 4, 5, 6, 8]),
        Err("permutation")
    ));
    assert!(matches!(g.sum(missing, 0), Err("unknown slot")));
    assert!(matches!(
        g.broadcast(missing, 0, false),
        Err("unknown slot")
    ));
    assert!(matches!(
        g.permute(missing, [0, 1, 2, 3, 4, 5, 6, 7]),
        Err("unknown slot")
    ));
    let y = g.sum(x, 0).unwrap();
    assert!(g.finish(y, true).is_ok());
}

#[test]
fn primitive_builders_reject_unknown_slots() {
    let mut g = Builder::new();
    let x = g.terminal();
    let bad = zkie_graph::plan::execution::Slot(9999);
    assert!(matches!(g.add_op(x, bad), Err("unknown slot")));
    assert!(matches!(g.sub(bad, x), Err("unknown slot")));
    assert!(matches!(g.mul(x, bad), Err("unknown slot")));
    assert!(matches!(g.max(bad, x), Err("unknown slot")));
    assert!(matches!(g.div(x, bad), Err("unknown slot")));
    assert!(matches!(g.sqrt(bad), Err("unknown slot")));
    let y = g.add_op(x, x).unwrap();
    assert!(matches!(g.mul(y, bad), Err("unknown slot")));
    assert!(g.finish(y, true).is_ok());
    let g = Builder::new();
    assert!(g.finish(bad, true).is_err());
}

mod support;
