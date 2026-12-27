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
            reciprocal_affine, reciprocal_bound, reciprocal_mean_row, reciprocal_square_link,
            reciprocal_square_row, reciprocal_statistics, reciprocal_tensor_product,
            reciprocal_variance,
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
    let mut s: Vec<_> = (0..12).map(|_| g.terminal()).collect();
    for _ in 0..10 {
        s.push(g.native_terminal(6, false).unwrap());
    }
    let row: Vec<_> = s[12..22]
        .iter()
        .map(|&v| g.native_broadcast(v, 14, (8..14).collect()).unwrap())
        .collect();
    let stats = reciprocal_statistics::append_squares(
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
    let roots: Vec<_> = stats
        .iter()
        .zip(row)
        .map(|(&a, b)| g.sub(a, b).unwrap())
        .collect();
    (g.finish_multi(roots.clone(), true).unwrap(), s, roots)
}
fn product_plan() -> (Plan, Vec<Slot>, Vec<Slot>) {
    let mut g = Builder::new();
    let mut s: Vec<_> = (0..15).map(|_| g.terminal()).collect();
    for _ in 0..3 {
        s.push(g.native_terminal(6, false).unwrap());
    }
    for _ in 0..6 {
        s.push(g.terminal());
    }
    let a = g.native_broadcast(s[15], 14, (8..14).collect()).unwrap();
    let b0 = g.native_broadcast(s[16], 14, (8..14).collect()).unwrap();
    let b1 = g.native_broadcast(s[17], 14, (8..14).collect()).unwrap();
    let base = g.public_constant(Scalar::new(1 << 20));
    let high = g.mul(b1, base).unwrap();
    let b = g.add_op(b0, high).unwrap();
    let config = zkie_graph::node::op_node::layer_norm::reciprocal_strategy::Config {
        centered_bits: 59,
        reciprocal_max: 165794422,
        input_fraction_bits: 51,
        reciprocal_fraction_bits: 19,
        output_fraction_bits: 12,
        output_bits: 18,
    };
    let strategy =
        zkie_graph::node::op_node::layer_norm::reciprocal_strategy::select(config).unwrap();
    let split = match strategy {
        zkie_graph::node::op_node::layer_norm::reciprocal_strategy::Strategy::Split(c) => {
            c.split_bits
        }
        _ => panic!("expected split strategy"),
    };
    assert!(split > 20 && split < 40);
    let mut roots = Vec::new();
    for chunk in 0..3 {
        let centered = g.sub(s[12 + chunk], a).unwrap();
        let input = reciprocal_tensor_product::Inputs {
            centered,
            multiplier: b,
            quotient: s[chunk],
            remainder: [s[3 + chunk], s[6 + chunk], s[9 + chunk]],
            middle_low: s[18 + chunk],
            middle_high: s[21 + chunk],
        };
        roots.extend(
            reciprocal_tensor_product::append_configured(
                &mut g,
                strategy,
                20,
                input.centered,
                input.multiplier,
                input.quotient,
                input.remainder,
                Some([input.middle_low, input.middle_high]),
            )
            .unwrap(),
        );
    }
    (g.finish_multi(roots.clone(), true).unwrap(), s, roots)
}
fn mean_plan(shift: u8) -> (Plan, Vec<Slot>, Vec<Slot>) {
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

fn affine_plan() -> (Plan, Vec<Slot>, Vec<Slot>) {
    let mut g = Builder::new();
    let mut s: Vec<_> = (0..3).map(|_| g.terminal()).collect();
    for _ in 0..6 {
        s.push(g.native_terminal(8, true).unwrap());
    }
    let mut roots = Vec::new();
    for chunk in 0..3 {
        let gamma = g
            .native_broadcast(s[3 + chunk], 14, (0..8).collect())
            .unwrap();
        let beta = g
            .native_broadcast(s[6 + chunk], 14, (0..8).collect())
            .unwrap();
        let cfg = reciprocal_affine::Config {
            normalized_fraction_bits: 12,
            normalized_bits: 18,
            gamma_fraction_bits: 12,
            gamma_bits: 14,
            beta_fraction_bits: 12,
            beta_bits: 14,
            output_fraction_bits: 12,
        };
        roots.push(reciprocal_affine::append(&mut g, cfg, s[chunk], gamma, beta).unwrap());
    }
    (g.finish_multi(roots.clone(), true).unwrap(), s, roots)
}
fn bound_plan() -> (Plan, Vec<Slot>, Vec<Slot>) {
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
    let shift: u8 = env::args()
        .nth(2)
        .ok_or("expected shift")?
        .parse()
        .map_err(|_| "shift")?;
    if shift != 58 {
        return Err("Q19 component fixture requires shift 58".into());
    }
    let raw = fs::read(path).map_err(|e| e.to_string())?;
    if raw.len() != 20 * 16384 * 8 {
        return Err("fixture shape".into());
    }
    let data: Vec<i64> = raw
        .chunks_exact(8)
        .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
        .collect();
    let bound_path = env::args().nth(3).ok_or("expected bound fixture")?;
    let bound_raw = fs::read(bound_path).map_err(|e| e.to_string())?;
    if bound_raw.len() != 211 * 64 * 8 {
        return Err("bound fixture shape".into());
    }
    let bd: Vec<i64> = bound_raw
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
    let (p, slots, outs) = plan();
    let mut values = HashMap::new();
    let mut commitments = HashMap::new();
    let mut openings = HashMap::new();
    let mut raw_values = Vec::new();
    for (i, &slot) in slots.iter().enumerate() {
        let raw: Vec<i64> = if i < 12 {
            data[i * 16384..(i + 1) * 16384].to_vec()
        } else {
            bd[(138 + i - 12) * 64..(139 + i - 12) * 64].to_vec()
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
    for (i, &slot) in slots.iter().enumerate().take(12) {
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
    bad.get_mut(&slots[0]).unwrap()[0] += Scalar::new(1);
    let bad_input: Vec<_> = bad.iter().map(|(&s, v)| (s, v.as_slice())).collect();
    let bad_tables = p
        .compute_from_terminals(&bad_input, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    if outs.iter().all(|o| bad_tables[o][0] == Scalar::new(0)) {
        return Err("bad feature input accepted".into());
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
    let feature_openings: Vec<_> = (0..12).map(|i| openings[&slots[i]].clone()).collect();
    let shared_openings: Vec<_> = (12..22).map(|i| openings[&slots[i]].clone()).collect();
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
    wrong[1].1.value += Scalar::new(1);
    if verify(&wrong).is_ok() {
        return Err("wrong column accepted".into());
    }
    let native = b.with_num_variables(6).map_err(|e| format!("{e:?}"))?;
    let (bp, bs, bo) = bound_plan();
    let mut bv = HashMap::new();
    let mut bc = HashMap::new();
    let mut bd_open = HashMap::new();
    let mut bv_raw = Vec::new();
    for (i, &slot) in bs.iter().enumerate() {
        let row: Vec<i64> = bd[i * 64..(i + 1) * 64].to_vec();
        let table: Vec<_> = row.iter().copied().map(range::signed).collect();
        let shared = if (138..148).contains(&i) {
            Some(i - 138)
        } else {
            None
        };
        let (root, opening) = if let Some(k) = shared {
            if row != raw_values[12 + k] {
                return Err(format!("shared statistic fixture mismatch {i}"));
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
    let ra_opening = bd_open[&bs[129]].clone();
    let b_openings = [bd_open[&bs[0]].clone(), bd_open[&bs[1]].clone()];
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
    let mut replacement = bv[&bs[138]].clone();
    replacement[0] += Scalar::new(1);
    let (replacement_root, _) = native
        .commit(&replacement, &mut native.context())
        .map_err(|e| format!("{e:?}"))?;
    let mut changed = bc.clone();
    changed.insert(bs[138], replacement_root);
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
        return Err("changed shared statistic accepted".into());
    }
    println!(
        "Feature square statistics and bound/square graph share ten row commitments; replaced statistic root rejected."
    );
    let source_path = env::args().nth(4).ok_or("expected source fixture")?;
    let source_raw = fs::read(source_path).map_err(|e| e.to_string())?;
    if source_raw.len() != 10 * 16384 * 8 {
        return Err("source fixture shape".into());
    }
    let source: Vec<i64> = source_raw
        .chunks_exact(8)
        .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
        .collect();
    let (pp, ps, po) = product_plan();
    let mut pv = HashMap::new();
    let mut pc = HashMap::new();
    let mut pd = HashMap::new();
    let mut pr = Vec::new();
    for (i, &slot) in ps.iter().enumerate() {
        let raw: Vec<i64> = if i < 12 {
            raw_values[i].clone()
        } else if i < 15 {
            source[(i - 12) * 16384..(i - 11) * 16384].to_vec()
        } else if i == 15 {
            (0..64).map(|r| source[3 * 16384 + r * 256]).collect()
        } else if i < 18 {
            bv_raw[i - 16].clone()
        } else {
            source[(i - 14) * 16384..(i - 13) * 16384].to_vec()
        };
        let table: Vec<_> = raw.iter().copied().map(range::signed).collect();
        let (root, opening) = if i < 12 {
            (commitments[&slots[i]].clone(), feature_openings[i].clone())
        } else if i == 16 || i == 17 {
            (bc[&bs[i - 16]].clone(), b_openings[i - 16].clone())
        } else {
            let backend = if i == 15 {
                b.with_num_variables(6)
            } else {
                b.with_num_variables(14)
            }
            .map_err(|e| format!("{e:?}"))?;
            backend
                .commit(&table, &mut backend.context())
                .map_err(|e| format!("{e:?}"))?
        };
        pv.insert(slot, table);
        pc.insert(slot, root);
        pd.insert(slot, opening);
        pr.push(raw);
    }
    let mut product_binding = b"reciprocal product source fixture v1".to_vec();
    for slot in &ps {
        let bytes = bincode::serialize(&pc[slot]).map_err(|e| e.to_string())?;
        product_binding.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        product_binding.extend_from_slice(&bytes);
    }
    let split = match zkie_graph::node::op_node::layer_norm::reciprocal_strategy::select(
        zkie_graph::node::op_node::layer_norm::reciprocal_strategy::Config {
            centered_bits: 59,
            reciprocal_max: 165794422,
            input_fraction_bits: 51,
            reciprocal_fraction_bits: 19,
            output_fraction_bits: 12,
            output_bits: 18,
        },
    )
    .map_err(|e| e.to_string())?
    {
        zkie_graph::node::op_node::layer_norm::reciprocal_strategy::Strategy::Split(c) => {
            c.split_bits
        }
        _ => return Err("expected split".into()),
    };
    for (i, &slot) in ps
        .iter()
        .enumerate()
        .filter(|(i, _)| *i >= 12 && *i != 16 && *i != 17)
    {
        let (min, bits) = if i <= 15 {
            (-(1i64 << 57), 58)
        } else if i < 21 {
            (0, split - 20)
        } else {
            (0, 40 - split)
        };
        let backend = if i == 15 {
            b.with_num_variables(6)
        } else {
            b.with_num_variables(14)
        }
        .map_err(|e| format!("{e:?}"))?;
        let mut scope = product_binding.clone();
        scope.extend_from_slice(&(i as u64).to_le_bytes());
        let proof = range::prove_bound(
            &Boundary,
            &backend,
            &pc[&slot],
            pd[&slot].clone(),
            &pr[i],
            min,
            bits,
            &scope,
        )
        .map_err(|e| e.to_string())?;
        range::verify_bound(&Boundary, &backend, &pc[&slot], min, bits, &proof, &scope)
            .map_err(|e| e.to_string())?;
    }
    let args: Vec<_> = pv.iter().map(|(&s, v)| (s, v.as_slice())).collect();
    let pt = pp
        .compute_from_terminals(&args, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    if po
        .iter()
        .any(|o| pt[o].iter().any(|&v| v != Scalar::new(0)))
    {
        return Err("product root mismatch".into());
    }
    let mut product_ctx = b.context();
    product_ctx.append(b"reciprocal-product-target", &product_binding);
    let product_claims: Vec<_> = po
        .iter()
        .map(|&o| {
            (
                o,
                Claim {
                    point: (0..14)
                        .map(|_| product_ctx.challenge(b"product-point"))
                        .collect(),
                    value: Scalar::new(0),
                },
            )
        })
        .collect();
    let pw = Witness {
        tables: pt.iter().map(|(&s, v)| (s, v.as_slice())).collect(),
        openings: pd,
    };
    let product_proof = pp
        .prove_multi_claims(&b, &pc, pw, &product_claims, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    product_plan()
        .0
        .verify_multi_claims(&b, &pc, &product_claims, &product_proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    let mut wrong = product_claims.clone();
    wrong[0].1.value += Scalar::new(1);
    if product_plan()
        .0
        .verify_multi_claims(&b, &pc, &wrong, &product_proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .is_ok()
    {
        return Err("wrong product claim accepted".into());
    }
    println!("All three Q/R chunks share commitments with feature statistics; B limbs share commitments with bound graph. X/A are independently committed.");
    // The mean graph reuses the same Q/R, B and RA roots as the other two graphs.
    let (mp, ms, mo) = mean_plan(shift);
    let mut mv = HashMap::new();
    let mut mc = HashMap::new();
    let mut md = HashMap::new();
    let mut mr = Vec::new();
    for (i, &slot) in ms.iter().enumerate() {
        let row: Vec<i64> = if i < 12 {
            raw_values[i].clone()
        } else if i < 14 {
            bv_raw[i - 12].clone()
        } else if i == 14 {
            bv_raw[129].clone()
        } else {
            (0..64).map(|r| data[i * 16384 + r * 256]).collect()
        };
        let table: Vec<_> = row.iter().copied().map(range::signed).collect();
        let (root, opening) = if i < 12 {
            (commitments[&slots[i]].clone(), feature_openings[i].clone())
        } else if i < 14 {
            (bc[&bs[i - 12]].clone(), b_openings[i - 12].clone())
        } else if i == 14 {
            (bc[&bs[129]].clone(), ra_opening.clone())
        } else {
            native
                .commit(&table, &mut native.context())
                .map_err(|e| format!("{e:?}"))?
        };
        mv.insert(slot, table);
        mc.insert(slot, root);
        md.insert(slot, opening);
        mr.push(row);
    }
    let mut mean_binding = b"reciprocal shared mean source v1".to_vec();
    for slot in &ms {
        let bytes = bincode::serialize(&mc[slot]).map_err(|e| e.to_string())?;
        mean_binding.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        mean_binding.extend_from_slice(&bytes);
    }
    for (i, &slot) in ms.iter().enumerate().skip(15) {
        let (min, bits) = if i < 18 { (0, 20) } else { (-(1i64 << 29), 30) };
        let mut scope = mean_binding.clone();
        scope.extend_from_slice(&(i as u64).to_le_bytes());
        let proof = range::prove_bound(
            &Boundary,
            &native,
            &mc[&slot],
            md[&slot].clone(),
            &mr[i],
            min,
            bits,
            &scope,
        )
        .map_err(|e| e.to_string())?;
        range::verify_bound(&Boundary, &native, &mc[&slot], min, bits, &proof, &scope)
            .map_err(|e| e.to_string())?;
    }
    let args: Vec<_> = mv.iter().map(|(&s, v)| (s, v.as_slice())).collect();
    let mt = mp
        .compute_from_terminals(&args, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    if mo
        .iter()
        .any(|o| mt[o].iter().any(|&v| v != Scalar::new(0)))
    {
        return Err("mean root mismatch".into());
    }
    let mut mean_ctx = b.context();
    mean_ctx.append(b"mean-target", &mean_binding);
    let mean_claims: Vec<_> = mo
        .iter()
        .map(|&o| {
            (
                o,
                Claim {
                    point: (0..14).map(|_| mean_ctx.challenge(b"mean-point")).collect(),
                    value: Scalar::new(0),
                },
            )
        })
        .collect();
    let mw = Witness {
        tables: mt.iter().map(|(&s, v)| (s, v.as_slice())).collect(),
        openings: md,
    };
    let mean_proof = mp
        .prove_multi_claims(&b, &mc, mw, &mean_claims, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    mean_plan(shift)
        .0
        .verify_multi_claims(&b, &mc, &mean_claims, &mean_proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    if mean_plan(shift)
        .0
        .verify_multi_claims(
            &b,
            &mc,
            &mean_claims[..mean_claims.len() - 1],
            &mean_proof,
            |p, s, phase| {
                zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
            },
        )
        .is_ok()
    {
        return Err("missing mean claim accepted".into());
    }
    println!("Mean graph shares Q/R, B and RA roots with product and bound graphs; missing mean claim rejected.");
    fn read_i64(path: &str) -> Result<Vec<i64>, String> {
        let raw = fs::read(path).map_err(|e| e.to_string())?;
        if raw.len() % 8 != 0 {
            return Err("affine encoding".into());
        }
        Ok(raw
            .chunks_exact(8)
            .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
            .collect())
    }
    let gamma = read_i64(&env::args().nth(5).ok_or("expected gamma")?)?;
    let beta = read_i64(&env::args().nth(6).ok_or("expected beta")?)?;
    let mut expected = read_i64(&env::args().nth(7).ok_or("expected output")?)?;
    if gamma.len() != 768 || beta.len() != 768 || expected.len() != 64 * 768 {
        return Err("affine fixture shape".into());
    }
    for row in 60..64 {
        for feature in 0..768 {
            expected[row * 768 + feature] = expected[feature];
        }
    }
    let feature_backend = b.with_num_variables(8).map_err(|e| format!("{e:?}"))?;
    let (ap, aslots, ao) = affine_plan();
    let mut av = HashMap::new();
    let mut ac = HashMap::new();
    let mut ad = HashMap::new();
    let mut ar = Vec::new();
    for (i, &slot) in aslots.iter().enumerate() {
        let raw: Vec<i64> = if i < 3 {
            raw_values[i].clone()
        } else if i < 6 {
            gamma[(i - 3) * 256..(i - 2) * 256].to_vec()
        } else {
            beta[(i - 6) * 256..(i - 5) * 256].to_vec()
        };
        let table: Vec<_> = raw.iter().copied().map(range::signed).collect();
        let (root, opening) = if i < 3 {
            (commitments[&slots[i]].clone(), feature_openings[i].clone())
        } else {
            feature_backend
                .commit(&table, &mut feature_backend.context())
                .map_err(|e| format!("{e:?}"))?
        };
        av.insert(slot, table);
        ac.insert(slot, root);
        ad.insert(slot, opening);
        ar.push(raw);
    }
    let mut affine_binding = b"reciprocal affine feature test v1".to_vec();
    for slot in &aslots {
        let bytes = bincode::serialize(&ac[slot]).map_err(|e| e.to_string())?;
        affine_binding.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        affine_binding.extend_from_slice(&bytes);
    }
    for (i, &slot) in aslots.iter().enumerate().skip(3) {
        let mut scope = affine_binding.clone();
        scope.extend_from_slice(&(i as u64).to_le_bytes());
        let proof = range::prove_bound(
            &Boundary,
            &feature_backend,
            &ac[&slot],
            ad[&slot].clone(),
            &ar[i],
            -(1i64 << 13),
            14,
            &scope,
        )
        .map_err(|e| e.to_string())?;
        range::verify_bound(
            &Boundary,
            &feature_backend,
            &ac[&slot],
            -(1i64 << 13),
            14,
            &proof,
            &scope,
        )
        .map_err(|e| e.to_string())?;
    }
    let args: Vec<_> = av.iter().map(|(&s, v)| (s, v.as_slice())).collect();
    let at = ap
        .compute_from_terminals(&args, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    for chunk in 0..3 {
        for row in 0..64 {
            for feature in 0..256 {
                if at[&ao[chunk]][row * 256 + feature]
                    != range::signed(expected[row * 768 + chunk * 256 + feature])
                {
                    return Err(format!("affine output mismatch at {row}:{chunk}:{feature}"));
                }
            }
        }
    }
    let mut affine_ctx = b.context();
    affine_ctx.append(b"affine-target", &affine_binding);
    let mut affine_claims = Vec::new();
    for chunk in 0..3 {
        let point: Vec<_> = (0..14)
            .map(|_| affine_ctx.challenge(b"affine-point"))
            .collect();
        let value = zkie_core::protocols::tensor::public::evaluate(&point, |i| {
            range::signed(expected[(i / 256) * 768 + chunk * 256 + i % 256])
        })
        .map_err(|e| e.to_string())?;
        affine_claims.push((ao[chunk], Claim { point, value }));
    }
    let aw = Witness {
        tables: at.iter().map(|(&s, v)| (s, v.as_slice())).collect(),
        openings: ad,
    };
    let affine_proof = ap
        .prove_multi_claims(&b, &ac, aw, &affine_claims, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    affine_plan()
        .0
        .verify_multi_claims(&b, &ac, &affine_claims, &affine_proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    let mut bad = affine_claims.clone();
    bad[0].1.value += Scalar::new(1);
    if affine_plan()
        .0
        .verify_multi_claims(&b, &ac, &bad, &affine_proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .is_ok()
    {
        return Err("wrong affine output accepted".into());
    }
    println!("Affine outputs matched 46,080 valid integer reference elements; wrong output claim rejected; Q commitments shared.");
    let m = zkie_core::metrics::snapshot();
    let count = |n: &str| m.iter().find(|v| v.0 == n).map(|v| v.1).unwrap_or(0);
    println!("10 feature statistic relation roots and 12 input ranges verified, 60 real rows; missing and incorrect roots rejected; changed feature input violates Compute; C={} O={} elapsed={:.3}s",count("pcs_commit"),count("pcs_open"),t.elapsed().as_secs_f64());
    println!("X/A are independently committed; range-bit reuse, authenticated upstream/static model commitments and Model are not connected. This is a component test only.");
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        process::exit(1)
    }
}
