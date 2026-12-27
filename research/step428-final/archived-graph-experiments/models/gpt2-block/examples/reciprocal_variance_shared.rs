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
        op_node::layer_norm::reciprocal_variance::{self, Config, Inputs},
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
fn plan(fraction_bits: u8) -> (Plan, Vec<Slot>, Vec<Slot>) {
    let mut g = Builder::new();
    let s: Vec<_> = (0..24).map(|_| g.terminal()).collect();
    let config = Config {
        features: 768,
        input_fraction_bits: fraction_bits,
        epsilon_numerator: 1,
        epsilon_denominator: 100000,
        limb_bits: 20,
        carry_bits: 24,
    };
    let inputs = Inputs {
        squared_deviations: &s[0..7],
        mean_remainder: s[7],
        variance: &s[8..16],
        carries: &s[16..23],
        mean_remainder_guard: s[23],
    };
    let roots = reciprocal_variance::append(&mut g, config, &inputs).unwrap();
    (g.finish_multi(roots.clone(), true).unwrap(), s, roots)
}
fn run() -> Result<(), String> {
    let path = env::args().nth(1).ok_or("expected fixture")?;
    let fraction_bits: u8 = env::args()
        .nth(2)
        .ok_or("expected input precision")?
        .parse()
        .map_err(|_| "input precision")?;
    let raw = fs::read(path).map_err(|e| e.to_string())?;
    if raw.len() != 24 * 256 * 8 {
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
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .map_err(|e| format!("{e:?}"))?;
    b.set_execution_pool(resources.pool());
    zkie_core::metrics::enable(true);
    zkie_core::metrics::reset();
    let t = Instant::now();
    let (p, slots, outs) = plan(fraction_bits);
    let mut values = HashMap::new();
    let mut commitments = HashMap::new();
    let mut openings = HashMap::new();
    for (i, &slot) in slots.iter().enumerate() {
        let a: Vec<_> = data[i * 256..(i + 1) * 256]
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
        let mut scope = binding.clone();
        scope.extend_from_slice(&(i as u64).to_le_bytes());
        let bits = if i == 7 || i == 23 {
            10
        } else if (16..23).contains(&i) {
            24
        } else {
            20
        };
        let min = if (16..23).contains(&i) {
            -(1i64 << 23)
        } else {
            0
        };
        let proof = range::prove_bound(
            &Boundary,
            &b,
            &commitments[&slot],
            openings[&slot].clone(),
            &data[i * 256..(i + 1) * 256],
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
    let mut bad = values.clone();
    bad.get_mut(&slots[7]).unwrap()[0] += Scalar::new(1);
    let bad_input: Vec<_> = bad.iter().map(|(&s, v)| (s, v.as_slice())).collect();
    let bad_tables = p
        .compute_from_terminals(&bad_input, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    if outs.iter().all(|o| bad_tables[o][0] == Scalar::new(0)) {
        return Err("wrong mean remainder accepted".into());
    }
    let mut ctx = b.context();
    ctx.append(b"shared-product-fixture", &binding);
    let claims: Vec<_> = outs
        .iter()
        .map(|&o| {
            (
                o,
                Claim {
                    point: (0..8).map(|_| ctx.challenge(b"column-point")).collect(),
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
    plan(fraction_bits)
        .0
        .verify_multi_claims(&b, &commitments, &claims, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    let verify = |claims: &[(Slot, Claim<Vec<Scalar>, Scalar>)]| {
        plan(fraction_bits).0.verify_multi_claims(
            &b,
            &commitments,
            claims,
            &proof,
            |p, s, phase| {
                zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
            },
        )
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
    println!("9 variance numerator columns and 24 input ranges verified, 60 real rows; missing and incorrect claim rejected; wrong remainder violates Compute relation; C={} O={} elapsed={:.3}s",count("pcs_commit"),count("pcs_open"),t.elapsed().as_secs_f64());
    println!("S and mean remainder are independently committed; no linkage to input-derived statistics or Model. This is a component test only.");
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        process::exit(1)
    }
}
