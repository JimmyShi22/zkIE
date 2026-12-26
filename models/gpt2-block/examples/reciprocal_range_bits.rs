//! Q19 remainder range/bit-reuse component, not a complete Model proof.
use std::{env, fs, process, time::Instant};
use zkie_core::{
    pcs::whir::{Backend, Commitment, Context, Opening, Parameters, ProverData, Scalar},
    protocols::{
        multipoint::Evaluation,
        opening::{OpeningBoundary, OpeningRole},
        range,
        tensor::{public, weighted_bits},
    },
};
use zkie_graph::{
    node::data_node::{whir_open, whir_verify},
    DataKind,
};
struct Boundary;
impl OpeningBoundary for Boundary {
    fn open(
        &self,
        b: &Backend,
        _: OpeningRole,
        root: &Commitment,
        data: ProverData,
        p: &Vec<Scalar>,
        ctx: &mut Context,
    ) -> Result<(Opening, Scalar), &'static str> {
        whir_open(b, DataKind::Dynamic, root, data, p, ctx)
    }
    fn verify(
        &self,
        b: &Backend,
        _: OpeningRole,
        root: &Commitment,
        p: &Vec<Scalar>,
        v: &Scalar,
        o: &Opening,
        ctx: &mut Context,
    ) -> Result<(), &'static str> {
        whir_verify(b, DataKind::Dynamic, root, p, v, o, ctx)
    }
}
fn run() -> Result<(), String> {
    let args: Vec<_> = env::args().collect();
    if args.len() != 2 {
        return Err("expected 65536-element remainder fixture".into());
    }
    let raw = fs::read(&args[1]).map_err(|e| e.to_string())?;
    if raw.len() != 65536 * 8 {
        return Err("fixture shape".into());
    }
    let values: Vec<i64> = raw
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let resources = zkie_engine::execution::resources::ExecutionResources::new(16)
        .map_err(|e| format!("{e:?}"))?;
    let mut backend = Backend::new(Parameters {
        version: 1,
        num_variables: 16,
        security_bits: 32,
        pow_bits: 10,
    })
    .map_err(|e| format!("{e:?}"))?;
    backend.set_execution_pool(resources.pool());
    zkie_core::metrics::enable(true);
    zkie_core::metrics::reset();
    let start = Instant::now();
    let prepared =
        range::prepare_shared_bits(&backend, &values, 0, 58).map_err(|e| e.to_string())?;
    let count = prepared.chunks.len();
    let point: Vec<_> = (0..16).map(|i| Scalar::new((i * 7 + 3) as u64)).collect();
    let mut claims = vec![Vec::new(); count];
    let mut proofs = Vec::new();
    for (limb_start, limb_width) in [(0, 20), (20, 20), (40, 18)] {
        let mut total = Scalar::new(0);
        for (idx, chunk) in prepared.chunks.iter().enumerate() {
            if chunk.start >= limb_start + limb_width || chunk.start + chunk.width <= limb_start {
                continue;
            }
            let spec = weighted_bits::Slice {
                row_variables: 16,
                chunk_start: chunk.start,
                chunk_width: chunk.width,
                limb_start,
                limb_width,
            };
            let mut contribution = vec![Scalar::new(0); values.len()];
            for bit in 0..chunk.width {
                let absolute = chunk.start + bit;
                if absolute >= limb_start && absolute < limb_start + limb_width {
                    for (i, v) in contribution.iter_mut().enumerate() {
                        *v += chunk.table[bit * values.len() + i]
                            * Scalar::new(1u64 << (absolute - limb_start));
                    }
                }
            }
            let value = public::evaluate(&point, |i| contribution[i]).map_err(|e| e.to_string())?;
            total += value;
            let claim = Evaluation {
                point: point.clone(),
                value,
            };
            let cb = backend
                .with_num_variables(16 + chunk.width.trailing_zeros() as usize)
                .map_err(|e| format!("{e:?}"))?;
            let (proof, pending) = weighted_bits::prove(
                &cb,
                &chunk.root,
                spec,
                &claim,
                b"d limb request",
                &chunk.table,
            )
            .map_err(|e| e.to_string())?;
            claims[idx].push(pending);
            proofs.push((idx, spec, claim, proof));
        }
        let mask = (1u64 << limb_width) - 1;
        let expected = public::evaluate(&point, |i| {
            Scalar::new(((values[i] as u64) >> limb_start) & mask)
        })
        .map_err(|e| e.to_string())?;
        if total != expected {
            return Err("limb evaluation mismatch".into());
        }
    }
    let (proof, input) = range::prove_virtual_prepared_bound(
        &Boundary,
        &backend,
        &values,
        0,
        58,
        b"d range request",
        prepared,
        &claims,
    )
    .map_err(|e| e.to_string())?;
    let layout = range::bit_chunk_layout(58, 16).map_err(|e| e.to_string())?;
    let mut verified = vec![Vec::new(); count];
    for (idx, spec, claim, p) in &proofs {
        let cb = backend
            .with_num_variables(16 + layout[*idx].1.trailing_zeros() as usize)
            .map_err(|e| format!("{e:?}"))?;
        verified[*idx].push(
            weighted_bits::verify(
                &cb,
                &proof.bit_roots()[*idx],
                *spec,
                claim,
                b"d limb request",
                p,
            )
            .map_err(|e| e.to_string())?,
        );
    }
    let checked = range::verify_virtual_prepared_bound(
        &Boundary,
        &backend,
        0,
        58,
        &proof,
        b"d range request",
        &verified,
    )
    .map_err(|e| e.to_string())?;
    if checked != input {
        return Err("range input claim".into());
    }
    let expected =
        public::evaluate(&input.point, |i| range::signed(values[i])).map_err(|e| e.to_string())?;
    if input.value != expected {
        return Err("range source mismatch".into());
    }
    let mut missing = verified.clone();
    let position = missing
        .iter()
        .position(|v| !v.is_empty())
        .ok_or("missing bit claims")?;
    missing[position].clear();
    if range::verify_virtual_prepared_bound(
        &Boundary,
        &backend,
        0,
        58,
        &proof,
        b"d range request",
        &missing,
    )
    .is_ok()
    {
        return Err("missing limb claim accepted".into());
    }
    let metrics = zkie_core::metrics::snapshot();
    let get = |name: &str| {
        metrics
            .iter()
            .find(|v| v.0 == name)
            .map(|v| v.1)
            .unwrap_or(0)
    };
    println!(
        "Q19 range and three bit slices verified: {} values, {} bit chunks, {} weighted claims",
        values.len(),
        count,
        proofs.len()
    );
    println!(
        "component PCS commits {} opens {}, elapsed {:.3}s",
        get("pcs_commit"),
        get("pcs_open"),
        start.elapsed().as_secs_f64()
    );
    println!("missing claim rejected; source claim remains pending; not a Model proof");
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        process::exit(1);
    }
}
