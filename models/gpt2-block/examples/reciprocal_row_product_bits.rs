//! Connect one row-product limb claim to the original remainder range bits.
//! The row claim and returned remainder source claim remain external obligations.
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
    node::data_node::{whir_open, whir_verify},
    DataKind,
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
fn read(path: &str) -> Result<Vec<i64>, String> {
    let raw = fs::read(path).map_err(|e| e.to_string())?;
    if raw.len() % 8 != 0 {
        return Err("fixture encoding".into());
    }
    Ok(raw
        .chunks_exact(8)
        .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
        .collect())
}
fn run() -> Result<(), String> {
    let args: Vec<_> = env::args().collect();
    if args.len() != 3 {
        return Err("expected statistics inputs and full remainder fixture".into());
    }
    let stats = read(&args[1])?;
    let raw = read(&args[2])?;
    if stats.len() != 12 * 16384 || raw.len() != 65536 {
        return Err("fixture shape".into());
    }
    let z: Vec<_> = stats[..16384].iter().copied().map(range::signed).collect();
    let mut rem = vec![0i64; 16384];
    for row in 0..60 {
        rem[row * 256..(row + 1) * 256].copy_from_slice(&raw[row * 768..row * 768 + 256]);
    }
    let limb: Vec<_> = rem
        .iter()
        .map(|&v| Scalar::new((v as u64) & ((1 << 20) - 1)))
        .collect();
    let resource = zkie_engine::execution::resources::ExecutionResources::new(16)
        .map_err(|e| format!("{e:?}"))?;
    let mut backend = Backend::new(Parameters {
        version: 1,
        num_variables: 14,
        security_bits: 32,
        pow_bits: 10,
    })
    .map_err(|e| format!("{e:?}"))?;
    backend.set_execution_pool(resource.pool());
    zkie_core::metrics::enable(true);
    zkie_core::metrics::reset();
    let start = Instant::now();
    let prepared = range::prepare_shared_bits(&backend, &rem, 0, 58).map_err(|e| e.to_string())?;
    let (zroot, zdata) = backend
        .commit(&z, &mut backend.context())
        .map_err(|e| format!("{e:?}"))?;
    let mut binding = b"d real row product component".to_vec();
    for root in std::iter::once(&zroot).chain(prepared.chunks.iter().map(|c| &c.root)) {
        let bytes = bincode::serialize(root).map_err(|e| e.to_string())?;
        binding.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        binding.extend_from_slice(&bytes);
    }
    let rp: Vec<_> = (0..6).map(|i| Scalar::new((i * 7 + 3) as u64)).collect();
    let rows: Vec<_> = (0..64)
        .map(|i| {
            (0..256).fold(Scalar::new(0), |s, j| {
                s + z[i * 256 + j] * limb[i * 256 + j]
            })
        })
        .collect();
    let claim = Evaluation {
        point: rp.clone(),
        value: public::evaluate(&rp, |i| rows[i]).map_err(|e| e.to_string())?,
    };
    let (product, zclaim, rclaim) =
        row_product::prove(&backend, 8, &claim, &binding, &z, &limb).map_err(|e| e.to_string())?;
    let (vz, vr) =
        row_product::verify(&backend, 8, &claim, &binding, &product).map_err(|e| e.to_string())?;
    if vz != zclaim || vr != rclaim {
        return Err("row product claim mismatch".into());
    }
    let mut wrong = claim.clone();
    wrong.value += Scalar::new(1);
    if row_product::verify(&backend, 8, &wrong, &binding, &product).is_ok() {
        return Err("wrong row claim accepted".into());
    }
    let mut zc = backend.context();
    backend
        .bind_commitment(&zroot, &mut zc)
        .map_err(|e| format!("{e:?}"))?;
    let (opening, zvalue) = whir_open(
        &backend,
        DataKind::Dynamic,
        &zroot,
        zdata,
        &zclaim.point,
        &mut zc,
    )
    .map_err(|e| e.to_string())?;
    if zvalue != zclaim.value {
        return Err("z opening mismatch".into());
    }
    let mut zv = backend.context();
    backend
        .bind_commitment(&zroot, &mut zv)
        .map_err(|e| format!("{e:?}"))?;
    whir_verify(
        &backend,
        DataKind::Dynamic,
        &zroot,
        &zclaim.point,
        &zclaim.value,
        &opening,
        &mut zv,
    )
    .map_err(|e| e.to_string())?;
    let count = prepared.chunks.len();
    let mut claims = vec![Vec::new(); count];
    let mut proofs = Vec::new();
    let mut sum = Scalar::new(0);
    for (idx, chunk) in prepared.chunks.iter().enumerate() {
        if chunk.start >= 20 {
            continue;
        }
        let spec = weighted_bits::Slice {
            row_variables: 14,
            chunk_start: chunk.start,
            chunk_width: chunk.width,
            limb_start: 0,
            limb_width: 20,
        };
        let mut table = vec![Scalar::new(0); 16384];
        for bit in 0..chunk.width {
            let k = chunk.start + bit;
            if k < 20 {
                for (j, v) in table.iter_mut().enumerate() {
                    *v += chunk.table[bit * 16384 + j] * Scalar::new(1u64 << k);
                }
            }
        }
        let value = public::evaluate(&rclaim.point, |j| table[j]).map_err(|e| e.to_string())?;
        sum += value;
        let c = Evaluation {
            point: rclaim.point.clone(),
            value,
        };
        let cb = backend
            .with_num_variables(14 + chunk.width.trailing_zeros() as usize)
            .map_err(|e| format!("{e:?}"))?;
        let (p, bitclaim) =
            weighted_bits::prove(&cb, &chunk.root, spec, &c, &binding, &chunk.table)
                .map_err(|e| e.to_string())?;
        claims[idx].push(bitclaim);
        proofs.push((idx, spec, c, p));
    }
    if sum != rclaim.value {
        return Err("limb contributions mismatch".into());
    }
    let (range_proof, source) = range::prove_virtual_prepared_bound(
        &Boundary, &backend, &rem, 0, 58, &binding, prepared, &claims,
    )
    .map_err(|e| e.to_string())?;
    let layout = range::bit_chunk_layout(58, 14).map_err(|e| e.to_string())?;
    let mut checked = vec![Vec::new(); count];
    let mut verified_sum = Scalar::new(0);
    for (idx, spec, c, p) in &proofs {
        if c.point != vr.point {
            return Err("limb point mismatch".into());
        }
        verified_sum += c.value;
        let cb = backend
            .with_num_variables(14 + layout[*idx].1.trailing_zeros() as usize)
            .map_err(|e| format!("{e:?}"))?;
        checked[*idx].push(
            weighted_bits::verify(&cb, &range_proof.bit_roots()[*idx], *spec, c, &binding, p)
                .map_err(|e| e.to_string())?,
        );
    }
    if verified_sum != vr.value {
        return Err("verified limb mismatch".into());
    }
    let vsource = range::verify_virtual_prepared_bound(
        &Boundary,
        &backend,
        0,
        58,
        &range_proof,
        &binding,
        &checked,
    )
    .map_err(|e| e.to_string())?;
    if source != vsource
        || source.value
            != public::evaluate(&source.point, |i| range::signed(rem[i]))
                .map_err(|e| e.to_string())?
    {
        return Err("source claim mismatch".into());
    }
    let mut missing = checked.clone();
    let index = missing
        .iter()
        .position(|v| !v.is_empty())
        .ok_or("empty claims")?;
    missing[index].clear();
    if range::verify_virtual_prepared_bound(
        &Boundary,
        &backend,
        0,
        58,
        &range_proof,
        &binding,
        &missing,
    )
    .is_ok()
    {
        return Err("missing bit claim accepted".into());
    }
    let metrics = zkie_core::metrics::snapshot();
    let get = |n: &str| metrics.iter().find(|v| v.0 == n).map(|v| v.1).unwrap_or(0);
    println!("row product -> original 58-bit range bits verified: 60 rows, one 256-feature chunk");
    println!(
        "{} bit chunks, {} weighted claims, PCS commits {}, opens {}, {:.3}s",
        count,
        proofs.len(),
        get("pcs_commit"),
        get("pcs_open"),
        start.elapsed().as_secs_f64()
    );
    println!("wrong row and missing bit claims rejected; row claim public in example; Z committed; remainder source still pending; not Model acceptance");
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        process::exit(1);
    }
}
