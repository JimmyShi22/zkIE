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
    node::{
        data_node::{whir_open, whir_verify},
        op_node::layer_norm::reciprocal_row_plan,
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
        openings,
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
    let m = zkie_core::metrics::snapshot();
    let count = |n: &str| m.iter().find(|v| v.0 == n).map(|v| v.1).unwrap_or(0);
    println!("shape-derived reciprocal row roots and input ranges verified, 60 real rows; missing and incorrect claim rejected; C={} O={} elapsed={:.3}s",count("pcs_commit"),count("pcs_open"),t.elapsed().as_secs_f64());
    println!(
        "different epsilon changes row-plan identity; identity is not yet bound to a Model DAG"
    );
    println!("Row sources independently committed; not connected to tensor input, shared bits or Model. This is a component test only.");
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        process::exit(1)
    }
}
