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
            reciprocal_affine, reciprocal_mean_compact, reciprocal_row_plan, reciprocal_statistics,
            reciprocal_strategy, reciprocal_tensor_product,
        },
    },
    plan::{execution::Slot, runtime::Witness},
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
    let frozen = Frozen::new(cfg).map_err(|e| e.to_string())?;
    let profile = frozen.profile().map_err(|e| e.to_string())?;
    if profile.product_shift != shift {
        return Err("profile shift".into());
    }
    let row_plan = reciprocal_row_plan::build(&frozen).map_err(|e| e.to_string())?;
    let identity = row_plan
        .frozen_identity(&frozen)
        .map_err(|e| format!("original identity: {e}"))?;
    let mut changed = cfg;
    changed.epsilon_numerator = 2;
    let changed_instance = Frozen::new(changed).map_err(|e| e.to_string())?;
    let changed_plan =
        reciprocal_row_plan::build(&changed_instance).map_err(|e| format!("changed plan: {e}"))?;
    if identity
        == changed_plan
            .frozen_identity(&changed_instance)
            .map_err(|e| format!("changed identity: {e}"))?
    {
        return Err("instance identity did not change".into());
    }
    let stat_slots = row_plan.statistics.clone();
    let reciprocal_slot = row_plan.reciprocal;
    let mean_remainder_slot = row_plan.mean_remainder;
    let terminals = row_plan.terminals.clone();
    let outs = row_plan.roots.clone();
    let p = row_plan.plan;
    let total = terminals.len();
    let raw = fs::read(path).map_err(|e| e.to_string())?;
    if raw.len() != total * 64 * 8 {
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
    let slots: Vec<_> = terminals.iter().map(|v| v.slot).collect();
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
    for (i, terminal) in terminals.iter().enumerate() {
        let (min, bits) = match terminal.range {
            reciprocal_row_plan::Range::Unsigned(bits) => (0, bits),
            reciprocal_row_plan::Range::Signed(bits) => (-(1i64 << (bits - 1)), bits),
            reciprocal_row_plan::Range::ImpliedByDigits => continue,
        };
        let slot = terminal.slot;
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
        openings: openings.clone(),
    };
    let proof = p
        .prove_multi_claims(&b, &commitments, witness, &claims, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    reciprocal_row_plan::build(&frozen)
        .unwrap()
        .plan
        .verify_multi_claims(&b, &commitments, &claims, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    let verify = |claims: &[(Slot, Claim<Vec<Scalar>, Scalar>)]| {
        reciprocal_row_plan::build(&frozen)
            .unwrap()
            .plan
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
    // Feature statistics and the row relation use the same native commitments.
    // Feature sources are still independently committed and require range/source binding.
    let feature_path = env::args().nth(3).ok_or("expected feature fixture")?;
    let bytes = fs::read(feature_path).map_err(|e| e.to_string())?;
    let feature: Vec<i64> = bytes
        .chunks_exact(8)
        .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
        .collect();
    let limbs = profile.remainder_limbs;
    let nf = 3 + 3 * limbs;
    if feature.len() < nf * 16384 {
        return Err("feature fixture shape".into());
    }
    let mut graph = Builder::new();
    let mut fs: Vec<_> = (0..nf).map(|_| graph.terminal()).collect();
    for _ in &stat_slots {
        fs.push(graph.native_terminal(6, false).map_err(|e| e.to_string())?);
    }
    let rows: Vec<_> = fs[nf..]
        .iter()
        .map(|&v| graph.native_broadcast(v, 14, (8..14).collect()).unwrap())
        .collect();
    let rs: Vec<Vec<Slot>> = (0..limbs)
        .map(|k| fs[3 + 3 * k..6 + 3 * k].to_vec())
        .collect();
    let stats = reciprocal_statistics::append_squares(
        &mut graph,
        reciprocal_statistics::Config {
            chunks: 3,
            feature_bits: 8,
            quotient_bits: 18,
            limb_bits: 20,
            limbs,
        },
        &fs[..3],
        &rs,
    )
    .map_err(|e| e.to_string())?;
    if stats.len() != stat_slots.len() {
        return Err("statistics count".into());
    }
    let roots: Vec<_> = stats
        .iter()
        .zip(rows)
        .map(|(&a, r)| graph.sub(a, r).unwrap())
        .collect();
    let fp = graph
        .finish_multi(roots.clone(), true)
        .map_err(|e| e.to_string())?;
    let full = b.with_num_variables(14).map_err(|e| format!("{e:?}"))?;
    let mut fv = HashMap::new();
    let mut fc = HashMap::new();
    let mut fo = HashMap::new();
    for (i, &slot) in fs[..nf].iter().enumerate() {
        let vals: Vec<_> = feature[i * 16384..(i + 1) * 16384]
            .iter()
            .copied()
            .map(range::signed)
            .collect();
        let (c, d) = full
            .commit(&vals, &mut full.context())
            .map_err(|e| format!("{e:?}"))?;
        fv.insert(slot, vals);
        fc.insert(slot, c);
        fo.insert(slot, d);
    }
    for (i, &source) in stat_slots.iter().enumerate() {
        let slot = fs[nf + i];
        fv.insert(slot, values[&source].clone());
        fc.insert(slot, commitments[&source].clone());
        fo.insert(slot, openings[&source].clone());
    }
    let fi: Vec<_> = fv.iter().map(|(&s, v)| (s, v.as_slice())).collect();
    let ft = fp
        .compute_from_terminals(&fi, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    if roots
        .iter()
        .any(|s| ft[s].iter().any(|&x| x != Scalar::new(0)))
    {
        return Err("feature statistics do not match row witness".into());
    }
    let mut fctx = full.context();
    fctx.append(b"row-feature-binding", &binding);
    let fclaims: Vec<_> = roots
        .iter()
        .map(|&s| {
            (
                s,
                Claim {
                    point: (0..14).map(|_| fctx.challenge(b"point")).collect(),
                    value: Scalar::new(0),
                },
            )
        })
        .collect();
    let fw = Witness {
        tables: ft.iter().map(|(&s, v)| (s, v.as_slice())).collect(),
        openings: fo.clone(),
    };
    let fproof = fp
        .clone()
        .prove_multi_claims(&full, &fc, fw, &fclaims, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    fp.clone()
        .verify_multi_claims(&full, &fc, &fclaims, &fproof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    let mut changed = fc.clone();
    let mut wrong_stat = fv[&fs[nf]].clone();
    wrong_stat[0] += Scalar::new(1);
    let (wrong_root, _) = b
        .commit(&wrong_stat, &mut b.context())
        .map_err(|e| format!("{e:?}"))?;
    changed.insert(fs[nf], wrong_root);
    if fp
        .verify_multi_claims(&full, &changed, &fclaims, &fproof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .is_ok()
    {
        return Err("changed shared statistic accepted".into());
    }
    println!(
        "{} feature statistics share native commitments with row plan; altered root rejected",
        stats.len()
    );
    // Reuse feature sources and the very same native B / mean-remainder roots.
    let cols = (usize::from(profile.reciprocal_bits) + 10)
        .div_ceil(20)
        .max(limbs)
        .max(usize::from(shift / 20) + 1);
    let expected = nf + 2 + cols + cols - 1;
    if feature.len() != expected * 16384 {
        return Err("mean feature fixture shape".into());
    }
    let mut mg = Builder::new();
    let mut ms: Vec<_> = (0..nf).map(|_| mg.terminal()).collect();
    for _ in nf..expected {
        ms.push(mg.native_terminal(6, false).map_err(|e| e.to_string())?);
    }
    let row: Vec<_> = ms[nf..]
        .iter()
        .map(|&s| mg.native_broadcast(s, 14, (8..14).collect()).unwrap())
        .collect();
    let rem: Vec<Vec<Slot>> = (0..limbs)
        .map(|k| ms[3 + 3 * k..6 + 3 * k].to_vec())
        .collect();
    let sums = reciprocal_statistics::append_means(
        &mut mg,
        reciprocal_statistics::Config {
            chunks: 3,
            feature_bits: 8,
            quotient_bits: 18,
            limb_bits: 20,
            limbs,
        },
        &ms[..3],
        &rem,
    )
    .map_err(|e| e.to_string())?;
    let mr = reciprocal_mean_compact::append(
        &mut mg,
        reciprocal_mean_compact::Config {
            features: 768,
            limb_bits: 20,
            quotient_bits: 18,
            reciprocal_bits: profile.reciprocal_bits,
            carry_bits: 30,
            shift,
        },
        &reciprocal_mean_compact::Inputs {
            quotient_sum: sums.quotient_sum,
            remainder_sums: &sums.remainder_sums,
            reciprocal: row[0],
            mean_remainder: row[1],
            rhs: &row[2..2 + cols],
            carries: &row[2 + cols..],
        },
    )
    .map_err(|e| e.to_string())?;
    let mp = mg
        .finish_multi(mr.clone(), true)
        .map_err(|e| e.to_string())?;
    let mut mv = HashMap::new();
    let mut mc = HashMap::new();
    let mut mo = HashMap::new();
    for i in 0..nf {
        mv.insert(ms[i], fv[&fs[i]].clone());
        mc.insert(ms[i], fc[&fs[i]].clone());
        mo.insert(ms[i], fo[&fs[i]].clone());
    }
    for i in nf..expected {
        let raw: Vec<i64> = (0..64).map(|r| feature[i * 16384 + r * 256]).collect();
        let vals: Vec<_> = raw.iter().copied().map(range::signed).collect();
        let source = if i == nf {
            Some(reciprocal_slot)
        } else if i == nf + 1 {
            Some(mean_remainder_slot)
        } else {
            None
        };
        let (c, d) = if let Some(src) = source {
            if values[&src] != vals {
                return Err("shared mean source mismatch".into());
            }
            (commitments[&src].clone(), openings[&src].clone())
        } else {
            b.commit(&vals, &mut b.context())
                .map_err(|e| format!("{e:?}"))?
        };
        mv.insert(ms[i], vals);
        mc.insert(ms[i], c);
        mo.insert(ms[i], d);
    }
    let mut mbind = binding.clone();
    for slot in &ms {
        let x = bincode::serialize(&mc[slot]).map_err(|e| e.to_string())?;
        mbind.extend_from_slice(&(x.len() as u64).to_le_bytes());
        mbind.extend_from_slice(&x);
    }
    for i in nf + 2..expected {
        let raw: Vec<i64> = (0..64).map(|r| feature[i * 16384 + r * 256]).collect();
        let (min, width) = if i < nf + 2 + cols {
            (0, 20)
        } else {
            (-(1i64 << 29), 30)
        };
        let mut scope = mbind.clone();
        scope.extend_from_slice(&(i as u64).to_le_bytes());
        let proof = range::prove_bound(
            &Boundary,
            &b,
            &mc[&ms[i]],
            mo[&ms[i]].clone(),
            &raw,
            min,
            width,
            &scope,
        )
        .map_err(|e| e.to_string())?;
        range::verify_bound(&Boundary, &b, &mc[&ms[i]], min, width, &proof, &scope)
            .map_err(|e| e.to_string())?;
    }
    let mi: Vec<_> = mv.iter().map(|(&s, v)| (s, v.as_slice())).collect();
    let mt = mp
        .compute_from_terminals(&mi, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    if mr
        .iter()
        .any(|s| mt[s].iter().any(|&x| x != Scalar::new(0)))
    {
        return Err("mean root mismatch".into());
    }
    let mut mctx = full.context();
    mctx.append(b"shared-mean-binding", &mbind);
    let mclaims: Vec<_> = mr
        .iter()
        .map(|&s| {
            (
                s,
                Claim {
                    point: (0..14).map(|_| mctx.challenge(b"mean-point")).collect(),
                    value: Scalar::new(0),
                },
            )
        })
        .collect();
    let mw = Witness {
        tables: mt.iter().map(|(&s, v)| (s, v.as_slice())).collect(),
        openings: mo,
    };
    let mproof = mp
        .clone()
        .prove_multi_claims(&full, &mc, mw, &mclaims, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    mp.clone()
        .verify_multi_claims(&full, &mc, &mclaims, &mproof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    let mut wrong_mc = mc.clone();
    let mut wrong_b = mv[&ms[nf]].clone();
    wrong_b[0] += Scalar::new(1);
    let (wrong_c, _) = b
        .commit(&wrong_b, &mut b.context())
        .map_err(|e| format!("{e:?}"))?;
    wrong_mc.insert(ms[nf], wrong_c);
    if mp
        .verify_multi_claims(&full, &wrong_mc, &mclaims, &mproof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .is_ok()
    {
        return Err("changed shared reciprocal accepted".into());
    }
    println!("mean graph reuses feature commitments and row B/RA commitments; changed B rejected");
    // Product graph shares Q/R and native B with the other component graphs.
    // X and A are independently bound here; they are not model source Claims.
    let source_path = env::args().nth(4).ok_or("expected product fixture")?;
    let raw = fs::read(source_path).map_err(|e| e.to_string())?;
    let source: Vec<i64> = raw
        .chunks_exact(8)
        .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
        .collect();
    let strategy = frozen.strategy();
    let split = match strategy {
        reciprocal_strategy::Strategy::Direct(_) => None,
        reciprocal_strategy::Strategy::Split(c) => Some(c.split_bits),
    };
    let source_tables = if split.is_some() { 10 } else { 17 };
    if source.len() != source_tables * 16384 {
        return Err("product fixture shape".into());
    }
    let mut pg = Builder::new();
    let mut ps: Vec<_> = (0..nf + 3).map(|_| pg.terminal()).collect();
    ps.push(pg.native_terminal(6, false).map_err(|e| e.to_string())?);
    ps.push(pg.native_terminal(6, false).map_err(|e| e.to_string())?);
    if split.is_some() {
        for _ in 0..6 {
            ps.push(pg.terminal());
        }
    }
    let aa = pg
        .native_broadcast(ps[nf + 3], 14, (8..14).collect())
        .map_err(|e| e.to_string())?;
    let bb = pg
        .native_broadcast(ps[nf + 4], 14, (8..14).collect())
        .map_err(|e| e.to_string())?;
    let zero = if limbs < 3 {
        Some(pg.public_constant(Scalar::new(0)))
    } else {
        None
    };
    let mut proots = Vec::new();
    for k in 0..3 {
        let centered = pg.sub(ps[nf + k], aa).map_err(|e| e.to_string())?;
        let rem = [
            ps[3 + k],
            if limbs > 1 { ps[6 + k] } else { zero.unwrap() },
            if limbs > 2 { ps[9 + k] } else { zero.unwrap() },
        ];
        let middle = split.map(|_| [ps[nf + 5 + k], ps[nf + 8 + k]]);
        proots.extend(
            reciprocal_tensor_product::append_configured(
                &mut pg, strategy, 20, centered, bb, ps[k], rem, middle,
            )
            .map_err(|e| e.to_string())?,
        );
    }
    let pp = pg
        .finish_multi(proots.clone(), true)
        .map_err(|e| e.to_string())?;
    let mut pv = HashMap::new();
    let mut pc = HashMap::new();
    let mut pd = HashMap::new();
    let mut product_raw = Vec::new();
    for (i, &slot) in ps.iter().enumerate() {
        let data: Vec<i64> = if i < nf {
            feature[i * 16384..(i + 1) * 16384].to_vec()
        } else if i < nf + 3 {
            let j = if split.is_some() { i - nf } else { 12 + i - nf };
            source[j * 16384..(j + 1) * 16384].to_vec()
        } else if i == nf + 3 {
            let j = if split.is_some() { 3 } else { 15 };
            (0..64).map(|r| source[j * 16384 + r * 256]).collect()
        } else if i == nf + 4 {
            values[&reciprocal_slot].iter().map(|_| 0).collect()
        } else {
            let j = 4 + i - (nf + 5);
            source[j * 16384..(j + 1) * 16384].to_vec()
        };
        let vals: Vec<_> = if i == nf + 4 {
            values[&reciprocal_slot].clone()
        } else {
            data.iter().copied().map(range::signed).collect()
        };
        let (c, d) = if i < nf {
            (fc[&fs[i]].clone(), fo[&fs[i]].clone())
        } else if i == nf + 4 {
            (
                commitments[&reciprocal_slot].clone(),
                openings[&reciprocal_slot].clone(),
            )
        } else {
            let backend = if i == nf + 3 { &b } else { &full };
            backend
                .commit(&vals, &mut backend.context())
                .map_err(|e| format!("{e:?}"))?
        };
        pv.insert(slot, vals);
        pc.insert(slot, c);
        pd.insert(slot, d);
        product_raw.push(data);
    }
    let mut pbind = mbind.clone();
    for slot in &ps {
        let x = bincode::serialize(&pc[slot]).map_err(|e| e.to_string())?;
        pbind.extend_from_slice(&(x.len() as u64).to_le_bytes());
        pbind.extend_from_slice(&x);
    }
    // Q/R source ranges and all product-only source / split ranges are checked.
    for (i, &slot) in ps.iter().enumerate() {
        if i == nf + 4 {
            continue;
        }
        let (min, bits) = if i < 3 {
            (-(1i64 << 17), 18)
        } else if i < nf {
            (0, 20)
        } else if i <= nf + 3 {
            (-(1i64 << (width - 1)), width)
        } else {
            let sp = split.ok_or("unexpected split data")?;
            (0, if i < nf + 8 { sp - 20 } else { 40 - sp })
        };
        let backend = if i == nf + 3 { &b } else { &full };
        let mut scope = pbind.clone();
        scope.extend_from_slice(&(i as u64).to_le_bytes());
        let proof = range::prove_bound(
            &Boundary,
            backend,
            &pc[&slot],
            pd[&slot].clone(),
            &product_raw[i],
            min,
            bits,
            &scope,
        )
        .map_err(|e| e.to_string())?;
        range::verify_bound(&Boundary, backend, &pc[&slot], min, bits, &proof, &scope)
            .map_err(|e| e.to_string())?;
    }
    let pi: Vec<_> = pv.iter().map(|(&s, v)| (s, v.as_slice())).collect();
    let pt = pp
        .compute_from_terminals(&pi, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    if proots
        .iter()
        .any(|s| pt[s].iter().any(|&x| x != Scalar::new(0)))
    {
        return Err("product root mismatch".into());
    }
    let mut pctx = full.context();
    pctx.append(b"shared-product-binding", &pbind);
    let pcl: Vec<_> = proots
        .iter()
        .map(|&s| {
            (
                s,
                Claim {
                    point: (0..14).map(|_| pctx.challenge(b"product-point")).collect(),
                    value: Scalar::new(0),
                },
            )
        })
        .collect();
    let pw = Witness {
        tables: pt.iter().map(|(&s, v)| (s, v.as_slice())).collect(),
        openings: pd,
    };
    let proof = pp
        .clone()
        .prove_multi_claims(&full, &pc, pw, &pcl, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    pp.clone()
        .verify_multi_claims(&full, &pc, &pcl, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    let mut wrong = pcl.clone();
    wrong[0].1.value += Scalar::new(1);
    if pp
        .verify_multi_claims(&full, &pc, &wrong, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .is_ok()
    {
        return Err("wrong product claim accepted".into());
    }
    println!("product graph shares Q/R and B with row/mean graphs; product source X/A remains standalone");
    // Affine component reuses the same normalized Z commitments.
    let read_values = |path: String| -> Result<Vec<i64>, String> {
        let bytes = fs::read(path).map_err(|e| e.to_string())?;
        if bytes.len() % 8 != 0 {
            return Err("affine fixture encoding".into());
        }
        Ok(bytes
            .chunks_exact(8)
            .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
            .collect())
    };
    let gamma = read_values(env::args().nth(5).ok_or("expected gamma")?)?;
    let beta = read_values(env::args().nth(6).ok_or("expected beta")?)?;
    let mut expected = read_values(env::args().nth(7).ok_or("expected output")?)?;
    if gamma.len() != 768 || beta.len() != 768 || expected.len() != 64 * 768 {
        return Err("affine fixture shape".into());
    }
    let zero_padding = env::args().nth(8).as_deref() == Some("zero");
    for row in 60..64 {
        for col in 0..768 {
            expected[row * 768 + col] = if zero_padding {
                beta[col]
            } else {
                expected[col]
            };
        }
    }
    let mut ag = Builder::new();
    let mut aslots: Vec<_> = (0..3).map(|_| ag.terminal()).collect();
    for _ in 0..6 {
        aslots.push(ag.native_terminal(8, true).map_err(|e| e.to_string())?);
    }
    let gwidth = (64 - (cfg.ports.gamma.max - cfg.ports.gamma.min).leading_zeros()) as u8;
    let bwidth = (64 - (cfg.ports.beta.max - cfg.ports.beta.min).leading_zeros()) as u8;
    let acfg = reciprocal_affine::Config {
        normalized_fraction_bits: cfg.normalized_fraction_bits,
        normalized_bits: cfg.normalized_total_bits,
        gamma_fraction_bits: cfg.ports.gamma.fraction_bits,
        gamma_bits: gwidth,
        beta_fraction_bits: cfg.ports.beta.fraction_bits,
        beta_bits: bwidth,
        output_fraction_bits: cfg.ports.y.fraction_bits,
    };
    let mut ao = Vec::new();
    for k in 0..3 {
        let gg = ag
            .native_broadcast(aslots[3 + k], 14, (0..8).collect())
            .map_err(|e| e.to_string())?;
        let bb = ag
            .native_broadcast(aslots[6 + k], 14, (0..8).collect())
            .map_err(|e| e.to_string())?;
        ao.push(
            reciprocal_affine::append(&mut ag, acfg, aslots[k], gg, bb)
                .map_err(|e| e.to_string())?,
        );
    }
    let ap = ag
        .finish_multi(ao.clone(), true)
        .map_err(|e| e.to_string())?;
    let fb = b.with_num_variables(8).map_err(|e| format!("{e:?}"))?;
    let mut av = HashMap::new();
    let mut ac = HashMap::new();
    let mut ad = HashMap::new();
    let mut ar = Vec::new();
    for (i, &slot) in aslots.iter().enumerate() {
        let vals: Vec<i64> = if i < 3 {
            feature[i * 16384..(i + 1) * 16384].to_vec()
        } else if i < 6 {
            gamma[(i - 3) * 256..(i - 2) * 256].to_vec()
        } else {
            beta[(i - 6) * 256..(i - 5) * 256].to_vec()
        };
        let field: Vec<_> = vals.iter().copied().map(range::signed).collect();
        let (c, d) = if i < 3 {
            (fc[&fs[i]].clone(), fo[&fs[i]].clone())
        } else {
            fb.commit(&field, &mut fb.context())
                .map_err(|e| format!("{e:?}"))?
        };
        av.insert(slot, field);
        ac.insert(slot, c);
        ad.insert(slot, d);
        ar.push(vals);
    }
    let mut abind = pbind.clone();
    for slot in &aslots {
        let x = bincode::serialize(&ac[slot]).map_err(|e| e.to_string())?;
        abind.extend_from_slice(&(x.len() as u64).to_le_bytes());
        abind.extend_from_slice(&x);
    }
    for i in 3..9 {
        let (min, bits) = if i < 6 {
            (cfg.ports.gamma.min, gwidth)
        } else {
            (cfg.ports.beta.min, bwidth)
        };
        let mut scope = abind.clone();
        scope.extend_from_slice(&(i as u64).to_le_bytes());
        let proof = range::prove_bound(
            &Boundary,
            &fb,
            &ac[&aslots[i]],
            ad[&aslots[i]].clone(),
            &ar[i],
            min,
            bits,
            &scope,
        )
        .map_err(|e| e.to_string())?;
        range::verify_bound(&Boundary, &fb, &ac[&aslots[i]], min, bits, &proof, &scope)
            .map_err(|e| e.to_string())?;
    }
    let ai: Vec<_> = av.iter().map(|(&s, v)| (s, v.as_slice())).collect();
    let at = ap
        .compute_from_terminals(&ai, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    for k in 0..3 {
        for row in 0..64 {
            for col in 0..256 {
                if at[&ao[k]][row * 256 + col] != range::signed(expected[row * 768 + k * 256 + col])
                {
                    return Err(format!("affine mismatch {row}:{k}:{col}"));
                }
            }
        }
    }
    let mut actx = full.context();
    actx.append(b"shared-affine-binding", &abind);
    let mut acl = Vec::new();
    for k in 0..3 {
        let point: Vec<_> = (0..14).map(|_| actx.challenge(b"affine-point")).collect();
        let value = zkie_core::protocols::tensor::public::evaluate(&point, |i| {
            range::signed(expected[(i / 256) * 768 + k * 256 + i % 256])
        })
        .map_err(|e| e.to_string())?;
        acl.push((ao[k], Claim { point, value }));
    }
    let aw = Witness {
        tables: at.iter().map(|(&s, v)| (s, v.as_slice())).collect(),
        openings: ad,
    };
    let proof = ap
        .clone()
        .prove_multi_claims(&full, &ac, aw, &acl, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    ap.clone()
        .verify_multi_claims(&full, &ac, &acl, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    let mut wrong = acl.clone();
    wrong[0].1.value += Scalar::new(1);
    if ap
        .verify_multi_claims(&full, &ac, &wrong, &proof, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .is_ok()
    {
        return Err("wrong affine output accepted".into());
    }
    println!("affine shares normalized inputs; 46080 valid output values match integer fixture; changed output rejected");
    let m = zkie_core::metrics::snapshot();
    let count = |n: &str| m.iter().find(|v| v.0 == n).map(|v| v.1).unwrap_or(0);
    println!("shape-derived reciprocal row roots and input ranges verified, 60 real rows; missing and incorrect claim rejected; C={} O={} elapsed={:.3}s",count("pcs_commit"),count("pcs_open"),t.elapsed().as_secs_f64());
    println!(
        "different epsilon changes row-plan identity; identity is not yet bound to a Model DAG"
    );
    println!("X/A independently committed; source bit reuse and Model binding remain unverified. This is a component test only.");
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        process::exit(1)
    }
}
