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
            reciprocal_bound, reciprocal_mean_row, reciprocal_statistics, reciprocal_variance,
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
fn bound_plan() -> (Plan, Vec<Slot>, Vec<Slot>) {
    let mut g = Builder::new();
    let s: Vec<_> = (0..138).map(|_| g.terminal()).collect();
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
    let roots = reciprocal_bound::append(
        &mut g,
        variance_config,
        &variance_inputs,
        19,
        &config,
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
    let shared_openings = [
        openings[&slots[12]].clone(),
        openings[&slots[13]].clone(),
        openings[&slots[14]].clone(),
    ];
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
    let bound_path = env::args().nth(3).ok_or("expected bound fixture")?;
    let bound_raw = fs::read(bound_path).map_err(|e| e.to_string())?;
    if bound_raw.len() != 138 * 256 * 8 {
        return Err("bound fixture shape".into());
    }
    let bd: Vec<i64> = bound_raw
        .chunks_exact(8)
        .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
        .collect();
    let native = b.with_num_variables(6).map_err(|e| format!("{e:?}"))?;
    let (bp, bs, bo) = bound_plan();
    let mut bv = HashMap::new();
    let mut bc = HashMap::new();
    let mut bd_open = HashMap::new();
    let mut bv_raw = Vec::new();
    for (i, &slot) in bs.iter().enumerate() {
        let row: Vec<i64> = (0..64).map(|r| bd[i * 256 + r]).collect();
        let table: Vec<_> = row.iter().copied().map(range::signed).collect();
        let shared = match i {
            0 => Some(0),
            1 => Some(1),
            129 => Some(2),
            _ => None,
        };
        let (root, opening) = if let Some(k) = shared {
            if row != raw_values[12 + k] {
                return Err(format!("shared B/RA fixture mismatch {i}"));
            }
            (
                commitments[&slots[12 + k]].clone(),
                shared_openings[k].clone(),
            )
        } else {
            native
                .commit(&table, &mut native.context())
                .map_err(|e| format!("{e:?}"))?
        };
        bv.insert(slot, table);
        bc.insert(slot, root);
        bd_open.insert(slot, opening);
        bv_raw.push(row);
    }
    let mut bound_binding = b"reciprocal shared bound fixture v1".to_vec();
    for slot in &bs {
        let bytes = bincode::serialize(&bc[slot]).map_err(|e| e.to_string())?;
        bound_binding.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        bound_binding.extend_from_slice(&bytes);
    }
    let mut bound_ranges = Vec::new();
    for (i, &slot) in bs.iter().enumerate() {
        let bits = if i < 44 || (72..96).contains(&i) || (119..129).contains(&i) {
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
        let min = if (130..137).contains(&i) {
            -(1i64 << 23)
        } else {
            0
        };
        let mut scope = bound_binding.clone();
        scope.extend_from_slice(&(i as u64).to_le_bytes());
        let r = range::prove_bound(
            &Boundary,
            &native,
            &bc[&slot],
            bd_open[&slot].clone(),
            &bv_raw[i],
            min,
            bits,
            &scope,
        )
        .map_err(|e| e.to_string())?;
        range::verify_bound(&Boundary, &native, &bc[&slot], min, bits, &r, &scope)
            .map_err(|e| e.to_string())?;
        bound_ranges.push(r);
    }
    let args: Vec<_> = bv.iter().map(|(&s, v)| (s, v.as_slice())).collect();
    let bt = bp
        .compute_from_terminals(&args, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    if bo
        .iter()
        .any(|o| bt[o].iter().any(|&v| v != Scalar::new(0)))
    {
        return Err("bound root mismatch".into());
    }
    let mut bound_ctx = native.context();
    bound_ctx.append(b"bound-target", &bound_binding);
    let bound_claims: Vec<_> = bo
        .iter()
        .map(|&o| {
            (
                o,
                Claim {
                    point: (0..6)
                        .map(|_| bound_ctx.challenge(b"bound-point"))
                        .collect(),
                    value: Scalar::new(0),
                },
            )
        })
        .collect();
    let bound_w = Witness {
        tables: bt.iter().map(|(&s, v)| (s, v.as_slice())).collect(),
        openings: bd_open,
    };
    let bound_proof = bp
        .prove_multi_claims(&native, &bc, bound_w, &bound_claims, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    bound_plan()
        .0
        .verify_multi_claims(&native, &bc, &bound_claims, &bound_proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    let mut replacement = bv[&bs[0]].clone();
    replacement[0] += Scalar::new(1);
    let (replacement_root, _) = native
        .commit(&replacement, &mut native.context())
        .map_err(|e| format!("{e:?}"))?;
    let mut changed = bc.clone();
    changed.insert(bs[0], replacement_root);
    if bound_plan()
        .0
        .verify_multi_claims(
            &native,
            &changed,
            &bound_claims,
            &bound_proof,
            |p, s, phase| {
                zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
            },
        )
        .is_ok()
    {
        return Err("changed shared B accepted".into());
    }
    println!(
        "Mean and reciprocal bound share both B-limb and RA commitments; replaced B root rejected."
    );
    let m = zkie_core::metrics::snapshot();
    let count = |n: &str| m.iter().find(|v| v.0 == n).map(|v| v.1).unwrap_or(0);
    println!("4 mean relation roots and 20 input ranges verified, 60 real rows; missing and incorrect roots rejected; changed remainder violates Compute; C={} O={} elapsed={:.3}s",count("pcs_commit"),count("pcs_open"),t.elapsed().as_secs_f64());
    println!("Q/R and row source data are not linked to X, range bits, or Model. This is a component test only.");
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        process::exit(1)
    }
}
