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
        op_node::layer_norm::{reciprocal_mean_row, reciprocal_statistics},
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
fn plan(shift: u8) -> (Plan, Vec<Slot>, Vec<Slot>) {
    let mut g = Builder::new();
    let mut s: Vec<_> = (0..12).map(|_| g.terminal()).collect();
    for _ in 0..8 {
        s.push(g.native_terminal(6, false).unwrap());
    }
    let row: Vec<_> = s[12..20]
        .iter()
        .map(|&x| g.native_broadcast(x, 14, (8..14).collect()).unwrap())
        .collect();
    let stats = reciprocal_statistics::append_means(
        &mut g,
        reciprocal_statistics::Config {
            chunks: 3,
            feature_bits: 8,
            quotient_bits: 18,
            limb_bits: 20,
            limbs: 3,
        },
        &s[..3],
        &[s[3..6].to_vec(), s[6..9].to_vec(), s[9..12].to_vec()],
    )
    .unwrap();
    let inputs = reciprocal_mean_row::Inputs {
        quotient_sum: stats.quotient_sum,
        remainder_sums: &stats.remainder_sums,
        reciprocal: &row[0..2],
        mean_remainder: row[2],
        rhs: &row[3..6],
        carries: &row[6..8],
    };
    let roots = reciprocal_mean_row::append(
        &mut g,
        reciprocal_mean_row::Config {
            features: 768,
            limb_bits: 20,
            quotient_bits: 18,
            carry_bits: 30,
            shift,
        },
        &inputs,
    )
    .unwrap();
    (g.finish_multi(roots.clone(), true).unwrap(), s, roots)
}
fn run() -> Result<(), String> {
    let path = env::args().nth(1).ok_or("expected fixture")?;
    let shift: u8 = env::args()
        .nth(2)
        .ok_or("expected shift")?
        .parse()
        .map_err(|_| "shift")?;
    let raw = fs::read(path).map_err(|e| e.to_string())?;
    if raw.len() != 20 * 16384 * 8 {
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
        num_variables: 14,
        security_bits: 32,
        pow_bits: 10,
    })
    .map_err(|e| format!("{e:?}"))?;
    b.set_execution_pool(resources.pool());
    zkie_core::metrics::enable(true);
    zkie_core::metrics::reset();
    let t = Instant::now();
    let (p, slots, outs) = plan(shift);
    let mut values = HashMap::new();
    let mut commitments = HashMap::new();
    let mut openings = HashMap::new();
    let mut raw_values = Vec::new();
    for (i, &slot) in slots.iter().enumerate() {
        let raw: Vec<i64> = if i < 12 {
            data[i * 16384..(i + 1) * 16384].to_vec()
        } else {
            (0..64).map(|r| data[i * 16384 + r * 256]).collect()
        };
        let a: Vec<_> = raw.iter().copied().map(range::signed).collect();
        let backend = if i < 12 {
            b.with_num_variables(14)
        } else {
            b.with_num_variables(6)
        }
        .map_err(|e| format!("{e:?}"))?;
        let (c, d) = backend
            .commit(&a, &mut backend.context())
            .map_err(|e| format!("{e:?}"))?;
        values.insert(slot, a);
        commitments.insert(slot, c);
        openings.insert(slot, d);
        raw_values.push(raw);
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
        let (min, bits) = if i < 3 {
            (-(1i64 << 17), 18)
        } else if i == 14 {
            (0, 10)
        } else if i >= 18 {
            (-(1i64 << 29), 30)
        } else {
            (0, 20)
        };
        let backend = if i < 12 {
            b.with_num_variables(14)
        } else {
            b.with_num_variables(6)
        }
        .map_err(|e| format!("{e:?}"))?;
        let proof = range::prove_bound(
            &Boundary,
            &backend,
            &commitments[&slot],
            openings[&slot].clone(),
            &raw_values[i],
            min,
            bits,
            &scope,
        )
        .map_err(|e| e.to_string())?;
        range::verify_bound(
            &Boundary,
            &backend,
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
    // Deliberately changed RA breaks the computed relation; source Claims are not connected yet.
    let mut bad = values.clone();
    bad.get_mut(&slots[14]).unwrap()[0] += Scalar::new(1);
    let bad_input: Vec<_> = bad.iter().map(|(&s, v)| (s, v.as_slice())).collect();
    let bad_tables = p
        .compute_from_terminals(&bad_input, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    if outs.iter().all(|o| bad_tables[o][0] == Scalar::new(0)) {
        return Err("bad mean remainder accepted".into());
    }
    let mut ctx = b.context();
    ctx.append(b"shared-product-fixture", &binding);
    let claims: Vec<_> = outs
        .iter()
        .map(|&o| {
            (
                o,
                Claim {
                    point: (0..14).map(|_| ctx.challenge(b"column-point")).collect(),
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
    plan(shift)
        .0
        .verify_multi_claims(&b, &commitments, &claims, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    let verify = |claims: &[(Slot, Claim<Vec<Scalar>, Scalar>)]| {
        plan(shift)
            .0
            .verify_multi_claims(&b, &commitments, claims, &proof, |p, s, phase| {
                zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
            })
    };
    if verify(&claims[..claims.len() - 1]).is_ok() {
        return Err("missing column accepted".into());
    }
    let mut wrong = claims.clone();
    wrong[1].1.value += Scalar::new(1);
    if verify(&wrong).is_ok() {
        return Err("wrong column accepted".into());
    }
    let m = zkie_core::metrics::snapshot();
    let count = |n: &str| m.iter().find(|v| v.0 == n).map(|v| v.1).unwrap_or(0);
    println!("4 mean relation roots and 20 input ranges verified, 60 real rows; missing and incorrect roots rejected; changed remainder violates Compute; C={} O={} elapsed={:.3}s",count("pcs_commit"),count("pcs_open"),t.elapsed().as_secs_f64());
    println!("Q/R and native 64-row witnesses are independently committed; not linked to X, range bits, or Model. This is a component test only.");
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        process::exit(1)
    }
}
