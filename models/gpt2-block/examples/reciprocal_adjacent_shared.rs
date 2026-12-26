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
        op_node::limb_carry::{self, ProductConfig},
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
    let slots: Vec<_> = (0..119).map(|_| g.terminal()).collect();
    let zero = g.public_constant(Scalar::new(0));
    let one = g.public_constant(Scalar::new(1));
    let base = g.public_constant(Scalar::new(1 << 20));
    let mut roots = Vec::new();
    let left0 = g.add_op(slots[0], one).unwrap();
    let incbase = g.mul(slots[118], base).unwrap();
    let right0 = g.add_op(slots[2], incbase).unwrap();
    roots.push(g.sub(left0, right0).unwrap());
    let left1 = g.add_op(slots[1], slots[118]).unwrap();
    roots.push(g.sub(left1, slots[3]).unwrap());
    for (left, right, out, na, nb, carry) in [
        (0, 0, 12, 2, 2, 44),
        (2, 2, 16, 2, 2, 47),
        (12, 4, 20, 4, 8, 50),
        (16, 4, 32, 4, 8, 61),
    ] {
        for col in 0..na + nb {
            let mut l = Vec::new();
            let mut r = Vec::new();
            for i in 0..na {
                if col >= i && col - i < nb {
                    l.push(slots[left + i]);
                    r.push(slots[right + col - i]);
                }
            }
            if l.is_empty() {
                l.push(zero);
                r.push(zero);
            }
            let ci = if col == 0 {
                zero
            } else {
                slots[carry + col - 1]
            };
            let co = if col == na + nb - 1 {
                zero
            } else {
                slots[carry + col]
            };
            roots.push(
                limb_carry::append_product(
                    &mut g,
                    ProductConfig {
                        limb_bits: 20,
                        carry_bits: 23,
                        terms: l.len(),
                    },
                    &l,
                    &r,
                    slots[out + col],
                    ci,
                    co,
                )
                .unwrap(),
            );
        }
    }
    for col in 0..12 {
        let j = g.public_constant(Scalar::new(if col == 8 { 56250 } else { 0 }));
        let jp = g.public_constant(Scalar::new(if col == 8 {
            56250
        } else if col == 0 {
            1
        } else {
            0
        }));
        let i1 = if col == 0 { zero } else { slots[96 + col - 1] };
        let o1 = if col == 11 { zero } else { slots[96 + col] };
        let i2 = if col == 0 { zero } else { slots[107 + col - 1] };
        let o2 = if col == 11 { zero } else { slots[107 + col] };
        roots.push(
            limb_carry::append_difference(&mut g, 20, j, slots[20 + col], slots[72 + col], i1, o1)
                .unwrap(),
        );
        roots.push(
            limb_carry::append_difference(&mut g, 20, slots[32 + col], jp, slots[84 + col], i2, o2)
                .unwrap(),
        );
    }
    (g.finish_multi(roots.clone(), true).unwrap(), slots, roots)
}
fn run() -> Result<(), String> {
    let path = env::args().nth(1).ok_or("expected fixture")?;
    let raw = fs::read(path).map_err(|e| e.to_string())?;
    if raw.len() != 119 * 256 * 8 {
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
    let (p, slots, outs) = plan();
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
        let bits = if i < 44 || (72..96).contains(&i) {
            20
        } else if i < 72 {
            23
        } else {
            1
        };
        let proof = range::prove_bound(
            &Boundary,
            &b,
            &commitments[&slot],
            openings[&slot].clone(),
            &data[i * 256..(i + 1) * 256],
            0,
            bits,
            &scope,
        )
        .map_err(|e| e.to_string())?;
        range::verify_bound(&Boundary, &b, &commitments[&slot], 0, bits, &proof, &scope)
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
    println!("58 adjacent-bound columns and 119 input ranges verified, 60 real rows; missing and incorrect column rejected; C={} O={} elapsed={:.3}s",count("pcs_commit"),count("pcs_open"),t.elapsed().as_secs_f64());
    println!("Operands are independently committed; no linkage to input-derived variance, positivity, or Model. This is a component test only.");
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        process::exit(1)
    }
}
