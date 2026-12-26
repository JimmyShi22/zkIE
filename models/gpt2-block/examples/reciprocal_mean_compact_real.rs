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
        op_node::layer_norm::{reciprocal_mean_compact, reciprocal_statistics},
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
fn plan(shift: u8, bits: u8) -> (Plan, Vec<Slot>, Vec<Slot>) {
    let r = usize::from(shift).div_ceil(20);
    let columns = (usize::from(bits) + 10)
        .div_ceil(20)
        .max(r)
        .max(usize::from(shift / 20) + 1);
    let f = 3 + 3 * r;
    let mut g = Builder::new();
    let mut s: Vec<_> = (0..f).map(|_| g.terminal()).collect();
    for _ in 0..(2 + columns + columns - 1) {
        s.push(g.native_terminal(6, false).unwrap());
    }
    let row: Vec<_> = s[f..]
        .iter()
        .map(|&x| g.native_broadcast(x, 14, (8..14).collect()).unwrap())
        .collect();
    let limbs: Vec<Vec<Slot>> = (0..r).map(|k| s[3 + 3 * k..6 + 3 * k].to_vec()).collect();
    let stats = reciprocal_statistics::append_means(
        &mut g,
        reciprocal_statistics::Config {
            chunks: 3,
            feature_bits: 8,
            quotient_bits: 18,
            limb_bits: 20,
            limbs: r,
        },
        &s[..3],
        &limbs,
    )
    .unwrap();
    let inputs = reciprocal_mean_compact::Inputs {
        quotient_sum: stats.quotient_sum,
        remainder_sums: &stats.remainder_sums,
        reciprocal: row[0],
        mean_remainder: row[1],
        rhs: &row[2..2 + columns],
        carries: &row[2 + columns..],
    };
    let roots = reciprocal_mean_compact::append(
        &mut g,
        reciprocal_mean_compact::Config {
            features: 768,
            limb_bits: 20,
            quotient_bits: 18,
            reciprocal_bits: bits,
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
    use zkie_graph::node::op_node::layer_norm::{
        reciprocal_instance::{Config, Frozen},
        PortBudget, PortPrecision, PortPrecisions,
    };
    let (fx, fb, width, bmax) = match shift {
        12 => (12, 12, 16, 1295268),
        58 => (51, 19, 58, 165794422),
        _ => return Err("unsupported test fixture".into()),
    };
    let budget = PortBudget {
        reference: "experimental",
        metric: "absolute",
        aggregation: "element",
        domain: "bounded inputs",
        numerator: 1,
        denominator: 1,
        worst_case: false,
    };
    let port = |fraction_bits, total_bits, min, max| PortPrecision {
        fraction_bits,
        total_bits,
        min,
        max,
        zero_point: 0,
        budget,
    };
    let limit = 1i64 << (width - 1);
    let x = port(fx, width, -limit, limit - 1);
    let affine = port(12, 14, -(1 << 13), (1 << 13) - 1);
    let output = port(12, 21, -(1 << 20), (1 << 20) - 1);
    let cfg = Config {
        features: 768,
        ports: PortPrecisions {
            x,
            a: x,
            b: port(fb, 29, 1, bmax),
            gamma: affine,
            beta: affine,
            y: output,
        },
        normalized_fraction_bits: 12,
        normalized_total_bits: 18,
        limb_bits: 20,
        epsilon_numerator: 1,
        epsilon_denominator: 100000,
    };
    let profile = Frozen::new(cfg)
        .map_err(|e| e.to_string())?
        .profile()
        .map_err(|e| e.to_string())?;
    let r = profile.remainder_limbs;
    let bits = profile.reciprocal_bits;
    let columns = (usize::from(bits) + 10)
        .div_ceil(20)
        .max(r)
        .max(usize::from(shift / 20) + 1);
    let feature = 3 + 3 * r;
    let total = feature + 2 + columns + columns - 1;
    let raw = fs::read(path).map_err(|e| e.to_string())?;
    if raw.len() != total * 16384 * 8 {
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
    let (p, slots, outs) = plan(shift, bits);
    let mut values = HashMap::new();
    let mut commitments = HashMap::new();
    let mut openings = HashMap::new();
    let mut raw_values = Vec::new();
    for (i, &slot) in slots.iter().enumerate() {
        let raw: Vec<i64> = if i < feature {
            data[i * 16384..(i + 1) * 16384].to_vec()
        } else {
            (0..64).map(|r| data[i * 16384 + r * 256]).collect()
        };
        let a: Vec<_> = raw.iter().copied().map(range::signed).collect();
        let backend = if i < feature {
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
        let (min, width) = if i < 3 {
            (-(1i64 << 17), 18)
        } else if i < feature {
            (0, 20)
        } else if i == feature {
            (0, bits)
        } else if i == feature + 1 {
            (0, 10)
        } else if i < feature + 2 + columns {
            (0, 20)
        } else {
            (-(1i64 << 29), 30)
        };
        let backend = if i < feature {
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
            width,
            &scope,
        )
        .map_err(|e| e.to_string())?;
        range::verify_bound(
            &Boundary,
            &backend,
            &commitments[&slot],
            min,
            width,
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
    bad.get_mut(&slots[feature + 1]).unwrap()[0] += Scalar::new(1);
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
    plan(shift, bits)
        .0
        .verify_multi_claims(&b, &commitments, &claims, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    let verify = |claims: &[(Slot, Claim<Vec<Scalar>, Scalar>)]| {
        plan(shift, bits)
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
    println!("shape-derived mean roots and input ranges verified, 60 real rows; missing and incorrect roots rejected; changed remainder violates Compute; C={} O={} elapsed={:.3}s",count("pcs_commit"),count("pcs_open"),t.elapsed().as_secs_f64());
    println!("Q/R and native row witnesses are independently committed; not linked to X, range bits, or Model. This is a component test only.");
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        process::exit(1)
    }
}
