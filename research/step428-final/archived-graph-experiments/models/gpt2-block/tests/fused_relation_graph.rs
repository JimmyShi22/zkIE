use std::collections::HashMap;
use zkie_core::{
    pcs::whir::{Backend, Parameters, Scalar},
    protocols::division::{constant_floor, wide_floor},
};
use zkie_graph::{
    node::op_node::layer_norm::{bounded_epsilon, fused_relation},
    plan::{execution::Slot, runtime::Witness},
};
mod support;
const C: u64 = 50518489208477310;
fn cfg() -> fused_relation::Config {
    fused_relation::Config {
        chunks: 3,
        feature_bits: 8,
        token_bits: 0,
        division: wide_floor::Config {
            numerator_min: -(1 << 58),
            numerator_bits: 59,
            quotient_min: -(1 << 17),
            quotient_bits: 18,
            product_min: -(1 << 59),
            product_bits: 60,
            denominator_min: 1 << 30,
            denominator_max: (3 << 44) - 1,
        },
        epsilon: bounded_epsilon::Config {
            features: 768,
            epsilon_numerator: 1,
            epsilon_denominator: 100000,
            divisor_fraction_bits: 39,
            correction_fraction_bits: 20,
            output_fraction_bits: 24,
            divisor_bits: 46,
            correction_bits: 27,
            limb_bits: 24,
            constant: C,
        },
        output_floor: constant_floor::Config {
            shift: 12,
            numerator_min: -(1 << 31),
            numerator_bits: 32,
            quotient_min: -(1 << 19),
            quotient_bits: 20,
        },
        input_fraction_bits: 51,
        normalized_fraction_bits: 12,
        weight_fraction_bits: 12,
        weight_bits: 14,
        output_bits: 21,
        mean_bits: 58,
        normalization_tolerance: 1 << 23,
    }
}
fn isqrt(n: u128) -> u64 {
    let mut lo = 0u128;
    let mut hi = 1u128 << 64;
    while lo + 1 < hi {
        let m = lo + (hi - lo) / 2;
        if m.checked_mul(m).is_some_and(|x| x <= n) {
            lo = m;
        } else {
            hi = m;
        }
    }
    lo as u64
}
#[test]
fn fused_zero_row_relation_roundtrip() {
    let p = fused_relation::build(cfg()).unwrap();
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let rb = b
        .with_num_variables(Backend::minimum_num_variables())
        .unwrap();
    let d = isqrt((1u128 << 78) / 100000);
    let h = C / d;
    let mut values: HashMap<Slot, Vec<Scalar>> = HashMap::new();
    let mut roots = HashMap::new();
    let mut opens = HashMap::new();
    for (&slot, value) in [(p.mean, 0), (p.divisor, d), (p.correction, h)]
        .iter()
        .map(|(s, v)| (s, v))
    {
        let raw = vec![Scalar::new(*value)];
        let mut padded = vec![Scalar::new(0); 1 << Backend::minimum_num_variables()];
        padded[0] = raw[0];
        let (root, data) = rb.commit(&padded, &mut rb.context()).unwrap();
        values.insert(slot, raw);
        roots.insert(slot, root);
        opens.insert(slot, data);
    }
    for slots in [&p.inputs, &p.outputs, &p.gammas, &p.betas] {
        for &slot in slots {
            let value = if p.gammas.contains(&slot) { 4096 } else { 0 };
            let raw = vec![Scalar::new(value); 256];
            let (root, data) = b.commit(&raw, &mut b.context()).unwrap();
            values.insert(slot, raw);
            roots.insert(slot, root);
            opens.insert(slot, data);
        }
    }
    // These openings authenticate the same terminals used by the relation.
    // They return claims that still need closure against the upstream graph
    // and the public model output; this is a component-only check.
    for (position, slot) in [p.inputs[0], p.outputs[0]].into_iter().enumerate() {
        let (claim, bridge) = zkie_graph::node::data_node::claim_bridge::prove(
            &b,
            &roots[&slot],
            opens[&slot].clone(),
            b"row-component",
            position as u64,
        )
        .unwrap();
        let verified = zkie_graph::node::data_node::claim_bridge::verify(
            &b,
            &roots[&slot],
            b"row-component",
            position as u64,
            &bridge,
        )
        .unwrap();
        assert_eq!(claim, verified);
        assert_eq!(
            claim.value,
            zkie_core::protocols::tensor::public::evaluate(&claim.point, |i| values[&slot][i],)
                .unwrap()
        );
    }
    let args: Vec<_> = values.iter().map(|(&s, v)| (s, v.as_slice())).collect();
    let computed = p
        .plan
        .compute_from_terminals(&args, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let out = computed[&p.root].clone();
    assert!(out.iter().all(|x| *x == Scalar::new(0)));
    let w = Witness {
        tables: computed.iter().map(|(k, v)| (*k, v.as_slice())).collect(),
        openings: opens,
    };
    let proof = p
        .plan
        .prove(&b, &roots, w, &out, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let proof = zkie_graph::plan::runtime::Proof::from_bytes(&proof.to_bytes().unwrap()).unwrap();
    fused_relation::build(cfg())
        .unwrap()
        .plan
        .verify(&b, &roots, &out, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
}

#[test]
#[ignore = "requires saved real-input fixtures"]
fn fused_real_first_row_relation_and_negative_controls() {
    use std::path::PathBuf;
    fn read(p: PathBuf) -> Vec<i64> {
        std::fs::read(p)
            .unwrap()
            .chunks_exact(8)
            .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
            .collect()
    }
    let numeric = PathBuf::from(std::env::var("ZKIE_LN2_NUMERIC").unwrap());
    let fused = PathBuf::from(std::env::var("ZKIE_FUSED_DIR").unwrap());
    let x = read(PathBuf::from(std::env::var("ZKIE_RESIDUAL").unwrap()));
    let y = read(fused.join("fused-output-q12.i64le"));
    let a = read(fused.join("row-aux.i64le"));
    let gamma = read(numeric.join("gamma-q12.i64le"));
    let beta = read(numeric.join("beta-q12.i64le"));
    let p = fused_relation::build(cfg()).unwrap();
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let rb = b
        .with_num_variables(Backend::minimum_num_variables())
        .unwrap();
    let mut values: HashMap<Slot, Vec<Scalar>> = HashMap::new();
    let mut roots = HashMap::new();
    let mut opens = HashMap::new();
    for (slot, v) in [(p.mean, a[0]), (p.divisor, a[1]), (p.correction, a[2])] {
        let raw = vec![zkie_core::protocols::range::signed(v)];
        let mut padded = vec![Scalar::new(0); 1 << Backend::minimum_num_variables()];
        padded[0] = raw[0];
        let (root, data) = rb.commit(&padded, &mut rb.context()).unwrap();
        values.insert(slot, raw);
        roots.insert(slot, root);
        opens.insert(slot, data);
    }
    for (slots, src) in [
        (&p.inputs, &x),
        (&p.outputs, &y),
        (&p.gammas, &gamma),
        (&p.betas, &beta),
    ] {
        for (i, &slot) in slots.iter().enumerate() {
            let raw: Vec<_> = src[i * 256..(i + 1) * 256]
                .iter()
                .copied()
                .map(zkie_core::protocols::range::signed)
                .collect();
            let (root, data) = b.commit(&raw, &mut b.context()).unwrap();
            values.insert(slot, raw);
            roots.insert(slot, root);
            opens.insert(slot, data);
        }
    }
    // A must be the Euclidean mean; D must be positive; H must satisfy
    // its epsilon quotient; a changed public output must not pass the root.
    for (slot, replacement) in [
        (p.mean, zkie_core::protocols::range::signed(a[0] + 1)),
        (p.divisor, Scalar::new(0)),
        (p.correction, zkie_core::protocols::range::signed(a[2] + 1)),
    ] {
        let mut bad = values.clone();
        bad.get_mut(&slot).unwrap()[0] = replacement;
        let args: Vec<_> = bad.iter().map(|(&s, v)| (s, v.as_slice())).collect();
        match fused_relation::build(cfg())
            .unwrap()
            .plan
            .compute_from_terminals(&args, |p, s, phase| {
                zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
            }) {
            Err(_) => (),
            Ok(t) => assert!(t[&p.root].iter().any(|v| *v != Scalar::new(0))),
        }
    }
    let mut bad = values.clone();
    bad.get_mut(&p.outputs[0]).unwrap()[0] += Scalar::new(1);
    let args: Vec<_> = bad.iter().map(|(&s, v)| (s, v.as_slice())).collect();
    let bad_out = fused_relation::build(cfg())
        .unwrap()
        .plan
        .compute_from_terminals(&args, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    assert!(bad_out[&p.root].iter().any(|v| *v != Scalar::new(0)));
    // Keep epsilon and the output internally consistent with an intentionally
    // incorrect doubled divisor; the normalization check must still reject it.
    let mut bad_norm = values.clone();
    let d2 = a[1] * 2;
    let h2 = (C as i64) / d2;
    bad_norm.get_mut(&p.divisor).unwrap()[0] = Scalar::new(d2 as u64);
    bad_norm.get_mut(&p.correction).unwrap()[0] = Scalar::new(h2 as u64);
    for chunk in 0..3 {
        for j in 0..256 {
            let idx = chunk * 256 + j;
            let z = (x[idx] - a[0]).div_euclid(d2);
            let yy = (z * gamma[idx]).div_euclid(4096) + beta[idx];
            bad_norm.get_mut(&p.outputs[chunk]).unwrap()[j] =
                zkie_core::protocols::range::signed(yy);
        }
    }
    let norm_args: Vec<_> = bad_norm.iter().map(|(&s, v)| (s, v.as_slice())).collect();
    match fused_relation::build(cfg())
        .unwrap()
        .plan
        .compute_from_terminals(&norm_args, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        }) {
        Err(_) => (),
        Ok(t) => assert!(t[&p.root].iter().any(|v| *v != Scalar::new(0))),
    }
    let args: Vec<_> = values.iter().map(|(&s, v)| (s, v.as_slice())).collect();
    let computed = p
        .plan
        .compute_from_terminals(&args, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let out = computed[&p.root].clone();
    assert!(out.iter().all(|x| *x == Scalar::new(0)));
    let w = Witness {
        tables: computed.iter().map(|(k, v)| (*k, v.as_slice())).collect(),
        openings: opens,
    };
    let proof = p
        .plan
        .prove(&b, &roots, w, &out, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let encoded = proof.to_bytes().unwrap();
    eprintln!("fused_one_row_proof_bytes={}", encoded.len());
    let proof = zkie_graph::plan::runtime::Proof::from_bytes(&encoded).unwrap();
    fused_relation::build(cfg())
        .unwrap()
        .plan
        .verify(&b, &roots, &out, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    let mut wrong = out.clone();
    wrong[0] += Scalar::new(1);
    assert!(fused_relation::build(cfg())
        .unwrap()
        .plan
        .verify(&b, &roots, &wrong, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .is_err());
    let mut wrong_static = roots.clone();
    wrong_static.insert(p.gammas[0], wrong_static[&p.betas[0]].clone());
    assert!(fused_relation::build(cfg())
        .unwrap()
        .plan
        .verify(&b, &wrong_static, &out, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .is_err());
    let mut wrong_roots = roots.clone();
    wrong_roots.insert(p.mean, wrong_roots[&p.divisor].clone());
    assert!(fused_relation::build(cfg())
        .unwrap()
        .plan
        .verify(&b, &wrong_roots, &out, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .is_err());
}

#[test]
#[ignore = "requires saved real-input fixtures; component benchmark only"]
fn fused_real_t64_component_measurement() {
    use std::{path::PathBuf, time::Instant};
    fn read(p: PathBuf) -> Vec<i64> {
        std::fs::read(p)
            .unwrap()
            .chunks_exact(8)
            .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
            .collect()
    }
    let numeric = PathBuf::from(std::env::var("ZKIE_LN2_NUMERIC").unwrap());
    let fused = PathBuf::from(std::env::var("ZKIE_FUSED_DIR").unwrap());
    let x = read(PathBuf::from(std::env::var("ZKIE_RESIDUAL").unwrap()));
    let y = read(fused.join("fused-output-q12.i64le"));
    let a = read(fused.join("rows-aux.i64le"));
    let gamma = read(numeric.join("gamma-q12.i64le"));
    let beta = read(numeric.join("beta-q12.i64le"));
    let mut config = cfg();
    config.token_bits = 6;
    let p = fused_relation::build(config).unwrap();
    let mut b = support::backend(Parameters {
        version: 1,
        num_variables: 14,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let resources = zkie_engine::execution::resources::ExecutionResources::new(16).unwrap();
    b.set_execution_pool(resources.pool());
    let rb = b.with_num_variables(6).unwrap();
    let fb = b.with_num_variables(8).unwrap();
    let mut values: HashMap<Slot, Vec<Scalar>> = HashMap::new();
    let mut roots = HashMap::new();
    let mut opens = HashMap::new();
    let commit_start = Instant::now();
    for (col, slot) in [p.mean, p.divisor, p.correction].into_iter().enumerate() {
        let raw: Vec<_> = (0..64)
            .map(|row| zkie_core::protocols::range::signed(a[3 * row + col]))
            .collect();
        let (root, data) = rb.commit(&raw, &mut rb.context()).unwrap();
        values.insert(slot, raw);
        roots.insert(slot, root);
        opens.insert(slot, data);
    }
    for (slots, src, is_output) in [(&p.inputs, &x, false), (&p.outputs, &y, true)] {
        for (chunk, &slot) in slots.iter().enumerate() {
            let mut raw = Vec::with_capacity(16384);
            for row in 0..64 {
                for j in 0..256 {
                    let index = row * 768 + chunk * 256 + j;
                    let v = if is_output && row >= 60 {
                        beta[chunk * 256 + j]
                    } else {
                        src[index]
                    };
                    raw.push(zkie_core::protocols::range::signed(v));
                }
            }
            let (root, data) = b.commit(&raw, &mut b.context()).unwrap();
            values.insert(slot, raw);
            roots.insert(slot, root);
            opens.insert(slot, data);
        }
    }
    for (slots, src) in [(&p.gammas, &gamma), (&p.betas, &beta)] {
        for (chunk, &slot) in slots.iter().enumerate() {
            let raw: Vec<_> = src[chunk * 256..(chunk + 1) * 256]
                .iter()
                .copied()
                .map(zkie_core::protocols::range::signed)
                .collect();
            let (root, data) = fb.commit(&raw, &mut fb.context()).unwrap();
            values.insert(slot, raw);
            roots.insert(slot, root);
            opens.insert(slot, data);
        }
    }
    eprintln!("fused_component_commit={:?}", commit_start.elapsed());
    let args: Vec<_> = values.iter().map(|(&s, v)| (s, v.as_slice())).collect();
    let start = Instant::now();
    let computed = p
        .plan
        .compute_from_terminals(&args, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    eprintln!("fused_component_inference={:?}", start.elapsed());
    let out = computed[&p.root].clone();
    assert!(out.iter().all(|x| *x == Scalar::new(0)));
    let w = Witness {
        tables: computed.iter().map(|(k, v)| (*k, v.as_slice())).collect(),
        openings: opens,
    };
    zkie_core::metrics::enable(true);
    zkie_core::metrics::reset();
    let start = Instant::now();
    let proof = p
        .plan
        .prove(&b, &roots, w, &out, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    eprintln!("fused_component_prove={:?}", start.elapsed());
    eprintln!(
        "fused_component_prove_metrics={:?}",
        zkie_core::metrics::snapshot()
    );
    let encoded = proof.to_bytes().unwrap();
    eprintln!("fused_component_proof_bytes={}", encoded.len());
    let proof = zkie_graph::plan::runtime::Proof::from_bytes(&encoded).unwrap();
    zkie_core::metrics::reset();
    let start = Instant::now();
    fused_relation::build(config)
        .unwrap()
        .plan
        .verify(&b, &roots, &out, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .unwrap();
    eprintln!("fused_component_verify={:?}", start.elapsed());
    eprintln!(
        "fused_component_verify_metrics={:?}",
        zkie_core::metrics::snapshot()
    );
}

#[test]
fn fused_integer_row_compute_handles_zero_and_invalid_inputs() {
    let c = cfg();
    let x = vec![0; 768];
    let gamma = vec![4096; 768];
    let beta = vec![0; 768];
    let row = zkie_graph::node::op_node::layer_norm::fused_compute::compute(c, &x, &gamma, &beta)
        .unwrap();
    assert_eq!(row.mean, 0);
    assert_eq!(row.divisor, isqrt((1u128 << 78) / 100000) as i64);
    assert!(row.normalized.iter().all(|x| *x == 0));
    assert!(row.output.iter().all(|x| *x == 0));
    assert!(
        zkie_graph::node::op_node::layer_norm::fused_compute::compute(c, &x[..767], &gamma, &beta)
            .is_err()
    );
    // Near the signed input envelope, the squared sum exceeds u128
    // after epsilon scaling; computation must not wrap in the host.
    let alternating: Vec<_> = (0..768)
        .map(|i| {
            if i % 2 == 0 {
                -(1i64 << 57)
            } else {
                (1i64 << 57) - 1
            }
        })
        .collect();
    let edge = zkie_graph::node::op_node::layer_norm::fused_compute::compute(
        c,
        &alternating,
        &gamma,
        &beta,
    )
    .unwrap();
    assert_eq!(edge.mean, -1);
    assert!(edge.divisor > (1i64 << 44));
    assert_eq!(edge.normalized.len(), 768);
    let mut bad_gamma = gamma;
    bad_gamma[0] = 1 << 13;
    assert!(
        zkie_graph::node::op_node::layer_norm::fused_compute::compute(c, &x, &bad_gamma, &beta)
            .is_err()
    );
}

#[test]
#[ignore = "requires saved real-input fixtures"]
fn fused_integer_compute_matches_independent_real_reference() {
    use std::path::PathBuf;
    fn read(p: PathBuf) -> Vec<i64> {
        std::fs::read(p)
            .unwrap()
            .chunks_exact(8)
            .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
            .collect()
    }
    let numeric = PathBuf::from(std::env::var("ZKIE_LN2_NUMERIC").unwrap());
    let fused = PathBuf::from(std::env::var("ZKIE_FUSED_DIR").unwrap());
    let x = read(PathBuf::from(std::env::var("ZKIE_RESIDUAL").unwrap()));
    let y = read(fused.join("fused-output-q12.i64le"));
    let aux = read(fused.join("rows-aux.i64le"));
    let gamma = read(numeric.join("gamma-q12.i64le"));
    let beta = read(numeric.join("beta-q12.i64le"));
    for i in 0..60 {
        let row = zkie_graph::node::op_node::layer_norm::fused_compute::compute(
            cfg(),
            &x[i * 768..(i + 1) * 768],
            &gamma,
            &beta,
        )
        .unwrap();
        assert_eq!(
            (row.mean, row.divisor, row.correction),
            (aux[i * 3], aux[i * 3 + 1], aux[i * 3 + 2])
        );
        assert_eq!(row.output, &y[i * 768..(i + 1) * 768]);
    }
}

#[test]
fn fused_instance_identity_binds_numerical_configuration_and_shape() {
    let original = cfg();
    let a = fused_relation::build(original)
        .unwrap()
        .frozen_identity()
        .unwrap();
    assert_eq!(
        a,
        fused_relation::build(original)
            .unwrap()
            .frozen_identity()
            .unwrap()
    );
    let mut changed = original;
    changed.normalization_tolerance += 1;
    assert_ne!(
        a,
        fused_relation::build(changed)
            .unwrap()
            .frozen_identity()
            .unwrap()
    );
    changed = original;
    changed.division.denominator_min += 1;
    assert_ne!(
        a,
        fused_relation::build(changed)
            .unwrap()
            .frozen_identity()
            .unwrap()
    );
    changed = original;
    changed.token_bits = 4;
    assert_ne!(
        a,
        fused_relation::build(changed)
            .unwrap()
            .frozen_identity()
            .unwrap()
    );
}
