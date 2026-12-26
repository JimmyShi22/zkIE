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
        op_node::layer_norm::{reciprocal_row_plan, reciprocal_statistics},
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
    let affine = port(12, 22, -(1 << 20), (1 << 20) - 1);
    let cfg = Config {
        features: 768,
        ports: PortPrecisions {
            x,
            a: x,
            b: port(fb, 29, 1, bmax),
            gamma: affine,
            beta: affine,
            y: affine,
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
        openings: fo,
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
    let m = zkie_core::metrics::snapshot();
    let count = |n: &str| m.iter().find(|v| v.0 == n).map(|v| v.1).unwrap_or(0);
    println!("shape-derived reciprocal row roots and input ranges verified, 60 real rows; missing and incorrect claim rejected; C={} O={} elapsed={:.3}s",count("pcs_commit"),count("pcs_open"),t.elapsed().as_secs_f64());
    println!(
        "different epsilon changes row-plan identity; identity is not yet bound to a Model DAG"
    );
    println!("Feature sources independently committed; not connected to X, shared bits, mean or Model. This is a component test only.");
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        process::exit(1)
    }
}
