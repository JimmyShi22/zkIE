//! Connect a row limb cross-product to two uses of the same range-bit witness.
//! Source and row claims remain external obligations.
use std::collections::HashMap;
use std::{env, fs, process, time::Instant};
use zkie_core::{
    pcs::whir::{Backend, Commitment, Context, Opening, Parameters, ProverData, Scalar},
    protocols::{
        multipoint::Evaluation,
        opening::{OpeningBoundary, OpeningRole},
        range,
        tensor::{public, row_product, weighted_bits},
    },
};
use zkie_graph::{
    builder::Builder,
    node::{
        data_node::{whir_open, whir_verify},
        op_node::rescale::reciprocal_product::{self, Config},
    },
    plan::{
        execution::Slot,
        runtime::{Plan, Witness},
    },
    Claim, DataKind,
};

fn source_plan() -> (Plan, [Slot; 2], Slot) {
    let mut g = Builder::new();
    let slots = [g.terminal(), g.terminal()];
    let parts = reciprocal_product::append(
        &mut g,
        slots[0],
        slots[1],
        Config {
            input_min: -(1i64 << 58),
            input_bits: 59,
            multiplier_max: 165794422,
            input_fraction_bits: 51,
            multiplier_fraction_bits: 19,
            output_fraction_bits: 12,
            split_bits: 32,
            output_bits: 18,
        },
    )
    .unwrap();
    let factor = g.public_constant(Scalar::new(1u64 << 32));
    let upper = g.mul(parts.remainder_high, factor).unwrap();
    let raw = g.add_op(parts.remainder_low, upper).unwrap();
    let bound = g.public_constant(Scalar::new(1u64 << 58));
    let guard = g.mul(parts.multiplier_guard, bound).unwrap();
    let root = g.add_op(raw, guard).unwrap();
    (g.finish(root, true).unwrap(), slots, root)
}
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
    let args: Vec<_> = env::args().collect();
    if args.len() != 3 {
        return Err("expected remainder and centered source fixtures".into());
    }
    let raw = fs::read(&args[1]).map_err(|e| e.to_string())?;
    if raw.len() != 65536 * 8 {
        return Err("fixture shape".into());
    }
    let source: Vec<i64> = raw
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let mut rem = vec![0i64; 16384];
    for row in 0..60 {
        rem[row * 256..(row + 1) * 256].copy_from_slice(&source[row * 768..row * 768 + 256]);
    }
    let limb0: Vec<_> = rem
        .iter()
        .map(|&r| Scalar::new((r as u64) & ((1 << 20) - 1)))
        .collect();
    let limb1: Vec<_> = rem
        .iter()
        .map(|&r| Scalar::new(((r as u64) >> 20) & ((1 << 20) - 1)))
        .collect();
    let resource = zkie_engine::execution::resources::ExecutionResources::new(16)
        .map_err(|e| format!("{e:?}"))?;
    let mut b = Backend::new(Parameters {
        version: 1,
        num_variables: 14,
        security_bits: 32,
        pow_bits: 10,
    })
    .map_err(|e| format!("{e:?}"))?;
    b.set_execution_pool(resource.pool());
    zkie_core::metrics::enable(true);
    zkie_core::metrics::reset();
    let start = Instant::now();
    let prepared = range::prepare_shared_bits(&b, &rem, 0, 58).map_err(|e| e.to_string())?;
    let centered = fs::read(&args[2]).map_err(|e| e.to_string())?;
    if centered.len() != 2 * 16384 * 8 {
        return Err("centered fixture shape".into());
    }
    let vals: Vec<i64> = centered
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let (source_plan, slots, root_slot) = source_plan();
    let mut source_tables = HashMap::new();
    let mut source_roots = HashMap::new();
    let mut source_openings = HashMap::new();
    for (i, slot) in slots.into_iter().enumerate() {
        let table: Vec<_> = vals[i * 16384..(i + 1) * 16384]
            .iter()
            .copied()
            .map(range::signed)
            .collect();
        let (root, data) = b
            .commit(&table, &mut b.context())
            .map_err(|e| format!("{e:?}"))?;
        source_tables.insert(slot, table);
        source_roots.insert(slot, root);
        source_openings.insert(slot, data);
    }
    let mut binding = b"d real limb cross product plus source".to_vec();
    for slot in slots {
        let bytes = bincode::serialize(&source_roots[&slot]).map_err(|e| e.to_string())?;
        binding.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        binding.extend_from_slice(&bytes);
    }
    for root in prepared.chunks.iter().map(|c| &c.root) {
        let bytes = bincode::serialize(root).map_err(|e| e.to_string())?;
        binding.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        binding.extend_from_slice(&bytes);
    }
    let rp: Vec<_> = (0..6).map(|i| Scalar::new((i * 7 + 3) as u64)).collect();
    let rows: Vec<_> = (0..64)
        .map(|i| {
            (0..256).fold(Scalar::new(0), |s, j| {
                s + limb0[i * 256 + j] * limb1[i * 256 + j]
            })
        })
        .collect();
    let root = Evaluation {
        point: rp.clone(),
        value: public::evaluate(&rp, |i| rows[i]).map_err(|e| e.to_string())?,
    };
    let (product, left, right) =
        row_product::prove(&b, 8, &root, &binding, &limb0, &limb1).map_err(|e| e.to_string())?;
    let (vl, vr) =
        row_product::verify(&b, 8, &root, &binding, &product).map_err(|e| e.to_string())?;
    if vl != left || vr != right {
        return Err("product claim mismatch".into());
    }
    let count = prepared.chunks.len();
    let mut pending = vec![Vec::new(); count];
    let mut proofs = Vec::new();
    for (start, width, claim) in [(0, 20, &left), (20, 20, &right)] {
        let mut total = Scalar::new(0);
        for (idx, chunk) in prepared.chunks.iter().enumerate() {
            if chunk.start >= start + width || chunk.start + chunk.width <= start {
                continue;
            }
            let spec = weighted_bits::Slice {
                row_variables: 14,
                chunk_start: chunk.start,
                chunk_width: chunk.width,
                limb_start: start,
                limb_width: width,
            };
            let mut table = vec![Scalar::new(0); 16384];
            for k in 0..chunk.width {
                let bit = chunk.start + k;
                if bit >= start && bit < start + width {
                    for (i, v) in table.iter_mut().enumerate() {
                        *v += chunk.table[k * 16384 + i] * Scalar::new(1u64 << (bit - start));
                    }
                }
            }
            let value = public::evaluate(&claim.point, |i| table[i]).map_err(|e| e.to_string())?;
            total += value;
            let c = Evaluation {
                point: claim.point.clone(),
                value,
            };
            let cb = b
                .with_num_variables(14 + chunk.width.trailing_zeros() as usize)
                .map_err(|e| format!("{e:?}"))?;
            let (proof, bit) =
                weighted_bits::prove(&cb, &chunk.root, spec, &c, &binding, &chunk.table)
                    .map_err(|e| e.to_string())?;
            pending[idx].push(bit);
            proofs.push((idx, start, spec, c, proof));
        }
        if total != claim.value {
            return Err("limb mismatch".into());
        }
    }
    let (range_proof, input) = range::prove_virtual_prepared_bound(
        &Boundary, &b, &rem, 0, 58, &binding, prepared, &pending,
    )
    .map_err(|e| e.to_string())?;
    let layout = range::bit_chunk_layout(58, 14).map_err(|e| e.to_string())?;
    let mut verified = vec![Vec::new(); count];
    let mut sums = [Scalar::new(0); 2];
    for (idx, start, spec, c, proof) in &proofs {
        let expected = if *start == 0 { &vl } else { &vr };
        if c.point != expected.point {
            return Err("limb point".into());
        }
        sums[usize::from(*start != 0)] += c.value;
        let cb = b
            .with_num_variables(14 + layout[*idx].1.trailing_zeros() as usize)
            .map_err(|e| format!("{e:?}"))?;
        verified[*idx].push(
            weighted_bits::verify(
                &cb,
                &range_proof.bit_roots()[*idx],
                *spec,
                c,
                &binding,
                proof,
            )
            .map_err(|e| e.to_string())?,
        );
    }
    if sums != [vl.value, vr.value] {
        return Err("limb aggregate".into());
    }
    let checked = range::verify_virtual_prepared_bound(
        &Boundary,
        &b,
        0,
        58,
        &range_proof,
        &binding,
        &verified,
    )
    .map_err(|e| e.to_string())?;
    if checked != input
        || input.value
            != public::evaluate(&input.point, |i| range::signed(rem[i]))
                .map_err(|e| e.to_string())?
    {
        return Err("source claim".into());
    }
    let args: Vec<_> = source_tables
        .iter()
        .map(|(&s, v)| (s, v.as_slice()))
        .collect();
    let tables = source_plan
        .compute_from_terminals(&args, |p, s, phase| {
            zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
        })
        .map_err(|e| e.to_string())?;
    for (i, value) in tables[&root_slot].iter().enumerate() {
        if *value != range::signed(rem[i]) {
            return Err(format!("remainder source mismatch {i}"));
        }
    }
    let witness = Witness {
        tables: tables.iter().map(|(&s, v)| (s, v.as_slice())).collect(),
        openings: source_openings,
    };
    let source_claim = Claim {
        point: input.point.clone(),
        value: input.value,
    };
    let source_proof = source_plan
        .prove_claims(
            &b,
            &source_roots,
            witness,
            &[source_claim.clone()],
            |p, s, phase| {
                zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
            },
        )
        .map_err(|e| e.to_string())?;
    let (verify, _, _) = self::source_plan();
    verify
        .verify_claims(
            &b,
            &source_roots,
            &[source_claim.clone()],
            &source_proof,
            |p, s, phase| {
                zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
            },
        )
        .map_err(|e| e.to_string())?;
    let mut wrong_source = source_claim;
    wrong_source.value += Scalar::new(1);
    let (verify, _, _) = self::source_plan();
    if verify
        .verify_claims(
            &b,
            &source_roots,
            &[wrong_source],
            &source_proof,
            |p, s, phase| {
                zkie_engine::scheduler::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
            },
        )
        .is_ok()
    {
        return Err("wrong remainder source accepted".into());
    }
    let mut missing = verified.clone();
    let idx = missing
        .iter()
        .position(|v| !v.is_empty())
        .ok_or("empty claims")?;
    missing[idx].pop();
    if range::verify_virtual_prepared_bound(&Boundary, &b, 0, 58, &range_proof, &binding, &missing)
        .is_ok()
    {
        return Err("missing claim accepted".into());
    }
    let m = zkie_core::metrics::snapshot();
    let get = |n: &str| m.iter().find(|v| v.0 == n).map(|v| v.1).unwrap_or(0);
    println!(
        "two-limb row cross-product -> same 58-bit range bits: 60 rows, one 256-feature chunk"
    );
    println!(
        "{count} shared bit chunks, {} limb claims, commits {}, opens {}, {:.3}s",
        proofs.len(),
        get("pcs_commit"),
        get("pcs_open"),
        start.elapsed().as_secs_f64()
    );
    println!(
        "remainder source linked to committed X-minus-A and B; row claim public; not Model acceptance"
    );
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        process::exit(1);
    }
}
