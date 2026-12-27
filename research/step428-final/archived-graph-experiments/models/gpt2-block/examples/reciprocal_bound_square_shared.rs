//! Shared-column bounded multiplication component; source limbs remain external.
use std::{collections::HashMap, env, fs, process, time::Instant};
use zkie_core::{
    pcs::whir::{Backend, Commitment, Context, Opening, Parameters, ProverData, Scalar},
    protocols::{
        opening::{OpeningBoundary, OpeningRole},
        range,
    },
    Transcript,
};
use zkie_graph::{
    builder::Builder,
    node::{
        data_node::{whir_open, whir_verify},
        op_node::layer_norm::{
            reciprocal_adjacent::{Config, Inputs},
            reciprocal_bound, reciprocal_square_link, reciprocal_square_row, reciprocal_variance,
        },
    },
    plan::{
        execution::Slot,
        runtime::{Plan, Witness},
    },
    Claim, DataKind,
};
struct Boundary;
impl OpeningBoundary for Boundary {
    fn open(
        &self,
        b: &Backend,
        _: OpeningRole,
        r: &Commitment,
        d: ProverData,
        p: &Vec<Scalar>,
        c: &mut Context,
    ) -> Result<(Opening, Scalar), &'static str> {
        whir_open(b, DataKind::Dynamic, r, d, p, c)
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
        whir_verify(b, DataKind::Dynamic, r, p, v, o, c)
    }
}
fn plan() -> (Plan, Vec<Slot>, Vec<Slot>) {
    let mut g = Builder::new();
    let s: Vec<_> = (0..211).map(|_| g.terminal()).collect();
    let config = Config {
        limb_bits: 20,
        carry_bits: 23,
        target: vec![0, 0, 0, 0, 0, 0, 0, 0, 56250, 0, 0, 0],
    };
    let inputs = Inputs {
        reciprocal: &s[0..2],
        successor: &s[2..4],
        predecessor: &s[119..121],
        predecessor_carry: &s[121..122],
        variance: &s[4..12],
        square: &s[12..16],
        successor_square: &s[16..20],
        lower_product: &s[20..32],
        upper_product: &s[32..44],
        square_carry: &s[44..47],
        successor_square_carry: &s[47..50],
        lower_carry: &s[50..61],
        upper_carry: &s[61..72],
        lower_gap: &s[72..84],
        upper_gap: &s[84..96],
        lower_borrow: &s[96..107],
        upper_borrow: &s[107..118],
        increment_carry: &s[118..119],
    };
    let variance_config = reciprocal_variance::Config {
        features: 768,
        input_fraction_bits: 51,
        epsilon_numerator: 1,
        epsilon_denominator: 100000,
        limb_bits: 20,
        carry_bits: 24,
    };
    let variance_inputs = reciprocal_variance::Inputs {
        squared_deviations: &s[122..129],
        mean_remainder: s[129],
        variance: &s[4..12],
        carries: &s[130..137],
        mean_remainder_guard: s[137],
    };
    assert!(reciprocal_bound::append(
        &mut g,
        variance_config,
        &variance_inputs,
        18,
        &config,
        &inputs
    )
    .is_err());
    let mut wrong_target = config.clone();
    wrong_target.target[0] += 1;
    assert!(reciprocal_bound::append(
        &mut g,
        variance_config,
        &variance_inputs,
        19,
        &wrong_target,
        &inputs
    )
    .is_err());
    let mut roots = reciprocal_bound::append(
        &mut g,
        variance_config,
        &variance_inputs,
        19,
        &config,
        &inputs,
    )
    .unwrap();
    let digits: Vec<[Slot; 3]> = (0..10)
        .map(|i| [s[148 + 3 * i], s[149 + 3 * i], s[150 + 3 * i]])
        .collect();
    let square = reciprocal_square_row::Inputs {
        statistics: &s[138..148],
        digits: &digits,
        output: &s[178..190],
        carries: &s[190..201],
    };
    roots.extend(reciprocal_square_row::append(&mut g, 58, &square).unwrap());
    roots.extend(
        reciprocal_square_link::append(
            &mut g,
            20,
            23,
            &s[12..16],
            &s[122..129],
            &s[178..190],
            &s[201..211],
        )
        .unwrap(),
    );
    (g.finish_multi(roots.clone(), true).unwrap(), s, roots)
}
fn run() -> Result<(), String> {
    let path = env::args().nth(1).ok_or("expected fixture")?;
    let raw = fs::read(path).map_err(|e| e.to_string())?;
    if raw.len() != 211 * 64 * 8 {
        return Err("fixture shape".into());
    }
    let data: Vec<i64> = raw
        .chunks_exact(8)
        .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
        .collect();
    let resources = zkie_engine::execution::resources::ExecutionResources::new(16)
        .map_err(|e| format!("{e:?}"))?;
    let mut b = Backend::new(Parameters {
        version: 1,
        num_variables: 6,
        security_bits: 32,
        pow_bits: 10,
    })
    .map_err(|e| format!("{e:?}"))?;
    b.set_execution_pool(resources.pool());
    zkie_core::metrics::enable(true);
    zkie_core::metrics::reset();
    let t = Instant::now();
    let (p, slots, outs) = plan();
    let mut values = HashMap::new();
    let mut commitments = HashMap::new();
    let mut openings = HashMap::new();
    for (i, &slot) in slots.iter().enumerate() {
        let a: Vec<_> = data[i * 64..(i + 1) * 64]
            .iter()
            .copied()
            .map(range::signed)
            .collect();
        let (c, d) = b
            .commit(&a, &mut b.context())
            .map_err(|e| format!("{e:?}"))?;
        values.insert(slot, a);
        commitments.insert(slot, c);
        openings.insert(slot, d);
    }
    let mut binding = b"reciprocal shared product component v1".to_vec();
    for slot in &slots {
        let c = bincode::serialize(&commitments[slot]).map_err(|e| e.to_string())?;
        binding.extend_from_slice(&(c.len() as u64).to_le_bytes());
        binding.extend_from_slice(&c);
    }
    let mut rp = Vec::new();
    for (i, &slot) in slots.iter().enumerate() {
        if (138..148).contains(&i) {
            continue;
        }
        let (min, bits) = if i < 138 {
            let w = if i < 44 || (72..96).contains(&i) || (119..129).contains(&i) {
                20
            } else if i < 72 {
                23
            } else if i == 129 || i == 137 {
                10
            } else if (130..137).contains(&i) {
                24
            } else {
                1
            };
            (
                if (130..137).contains(&i) {
                    -(1i64 << 23)
                } else {
                    0
                },
                w,
            )
        } else if i < 178 {
            (-(1i64 << 20), 21)
        } else if i < 190 {
            (0, 20)
        } else if i < 201 {
            (-(1i64 << 29), 30)
        } else {
            (0, 23)
        };
        let mut scope = binding.clone();
        scope.extend_from_slice(&(i as u64).to_le_bytes());
        let proof = range::prove_bound(
            &Boundary,
            &b,
            &commitments[&slot],
            openings[&slot].clone(),
            &data[i * 64..(i + 1) * 64],
            min,
            bits,
            &scope,
        )
        .map_err(|e| e.to_string())?;
        range::verify_bound(
            &Boundary,
            &b,
            &commitments[&slot],
            min,
            bits,
            &proof,
            &scope,
        )
        .map_err(|e| e.to_string())?;
        rp.push(proof);
    }
    let inputs: Vec<_> = values.iter().map(|(&s, v)| (s, v.as_slice())).collect();
    let tables = p
        .compute_from_terminals(&inputs, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    if outs
        .iter()
        .any(|o| tables[o].iter().any(|&v| v != Scalar::new(0)))
    {
        return Err("nonzero product column".into());
    }
    // Setting B=0 cannot satisfy a range-checked predecessor B-1.
    let mut zero_b = values.clone();
    for index in [0usize, 1, 119, 120, 121] {
        zero_b.get_mut(&slots[index]).unwrap()[0] = Scalar::new(0);
    }
    let bad_input: Vec<_> = zero_b.iter().map(|(&s, v)| (s, v.as_slice())).collect();
    let bad_tables = p
        .compute_from_terminals(&bad_input, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    if outs.iter().all(|o| bad_tables[o][0] == Scalar::new(0)) {
        return Err("zero reciprocal accepted".into());
    }
    let mut ctx = b.context();
    ctx.append(b"shared-product-fixture", &binding);
    let claims: Vec<_> = outs
        .iter()
        .map(|&o| {
            (
                o,
                Claim {
                    point: (0..6).map(|_| ctx.challenge(b"column-point")).collect(),
                    value: Scalar::new(0),
                },
            )
        })
        .collect();
    let witness = Witness {
        tables: tables.iter().map(|(&s, v)| (s, v.as_slice())).collect(),
        openings,
    };
    let proof = p
        .prove_multi_claims(&b, &commitments, witness, &claims, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    plan()
        .0
        .verify_multi_claims(&b, &commitments, &claims, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    let verify = |claims: &[(Slot, Claim<Vec<Scalar>, Scalar>)]| {
        plan()
            .0
            .verify_multi_claims(&b, &commitments, claims, &proof, |p, s, phase| {
                zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
            })
    };
    if verify(&claims[..claims.len() - 1]).is_ok() {
        return Err("missing column accepted".into());
    }
    let mut wrong = claims.clone();
    wrong[4].1.value += Scalar::new(1);
    if verify(&wrong).is_ok() {
        return Err("wrong column accepted".into());
    }
    let m = zkie_core::metrics::snapshot();
    let count = |n: &str| m.iter().find(|v| v.0 == n).map(|v| v.1).unwrap_or(0);
    println!("103 bound, square and product roots and 201 input ranges verified, 60 real rows; missing and incorrect column and zero reciprocal rejected; C={} O={} elapsed={:.3}s",count("pcs_commit"),count("pcs_open"),t.elapsed().as_secs_f64());
    println!("B², squared-deviation and square-output limbs are shared; source statistics and input remain independently committed, not linked to Model. This is a component test only.");
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        process::exit(1)
    }
}
