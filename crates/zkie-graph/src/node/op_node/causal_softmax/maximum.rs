//! Row maximum using a fixed mask and a tensor-shaped binary reduction.
//! The caller must bind the score root, canonical mask root, row maximum
//! root, configuration and all other node claims.
use crate::node::data_node::GraphBoundary;
use zkie_core::pcs::whir::{Backend, Commitment, ProverData, Scalar};
use zkie_core::protocols::{
    arithmetic::{affine, bounded_max, pointwise_product as product},
    range, tensor_bit_view as view, tensor_broadcast as broadcast,
};
const B: i64 = 1 << 60;
#[derive(serde::Serialize, serde::Deserialize)]
struct Layer {
    roots: bounded_max::Roots,
    proof: bounded_max::Proof,
    left: view::Proof,
    right: view::Proof,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct MaximumProof {
    shifted: Commitment,
    product_root: Commitment,
    masked: Commitment,
    maximum: Commitment,
    shift: affine::Proof,
    mask: product::Proof,
    unshift: affine::Proof,
    layers: Vec<Layer>,
    broadcast: broadcast::Proof,
}
impl MaximumProof {
    pub fn maximum_root(&self) -> &Commitment {
        &self.maximum
    }
    pub fn masked_root(&self) -> &Commitment {
        &self.masked
    }
}
pub struct MaximumWitness {
    pub maximum: ProverData,
    pub masked: ProverData,
}
fn signed(v: i64) -> Scalar {
    range::signed(v)
}
fn shape(r: &Backend, t: &Backend) -> Result<(usize, usize), &'static str> {
    let k = t
        .num_variables()
        .checked_sub(r.num_variables())
        .ok_or("maximum shape")?;
    if k > 6 {
        return Err("maximum width");
    }
    let rows = 1usize
        .checked_shl(r.num_variables() as u32)
        .ok_or("maximum shape")?;
    Ok((rows, 1usize << k))
}
fn shift_statement(score: &Commitment, shifted: &Commitment) -> affine::Statement {
    affine::Statement {
        roots: vec![shifted.clone(), score.clone()],
        coefficients: vec![signed(1), signed(-1)],
        constant: signed(-B),
    }
}
fn unshift_statement(masked: &Commitment, product: &Commitment) -> affine::Statement {
    affine::Statement {
        roots: vec![masked.clone(), product.clone()],
        coefficients: vec![signed(1), signed(-1)],
        constant: signed(B),
    }
}
#[allow(clippy::too_many_arguments)]
pub fn prove_maximum(
    rows: &Backend,
    tensor: &Backend,
    scores: &[i64],
    score_root: &Commitment,
    score_data: &ProverData,
    mask: &[i64],
    binding: &[u8],
) -> Result<(Vec<i64>, Commitment, MaximumProof, MaximumWitness), &'static str> {
    let (n, width) = shape(rows, tensor)?;
    let size = n * width;
    if binding.is_empty()
        || scores.len() != size
        || mask.len() != size
        || scores.iter().any(|&x| !(-B..=B).contains(&x))
        || mask.iter().any(|&x| x != 0 && x != 1)
    {
        return Err("maximum input");
    }
    let shifted: Vec<_> = scores.iter().map(|&x| x + B).collect();
    let prod: Vec<_> = shifted.iter().zip(mask).map(|(&x, &m)| x * m).collect();
    let masked: Vec<_> = prod.iter().map(|&x| x - B).collect();
    let vs: Vec<_> = shifted.iter().copied().map(signed).collect();
    let ms: Vec<_> = mask.iter().copied().map(signed).collect();
    let ps: Vec<_> = prod.iter().copied().map(signed).collect();
    let ss: Vec<_> = masked.iter().copied().map(signed).collect();
    let (sr, sd) = tensor
        .commit(&vs, &mut tensor.context())
        .map_err(|_| "max shifted commit")?;
    let (mr, md) = tensor
        .commit(&ms, &mut tensor.context())
        .map_err(|_| "max mask commit")?;
    let (pr, pd) = tensor
        .commit(&ps, &mut tensor.context())
        .map_err(|_| "max product commit")?;
    let (mut current_root, mut current_data) = tensor
        .commit(&ss, &mut tensor.context())
        .map_err(|_| "max masked commit")?;
    let shift = affine::prove(
        &GraphBoundary,
        affine::Version::Variables(tensor.num_variables()),
        tensor,
        &shift_statement(score_root, &sr),
        &[sd.clone(), score_data.clone()],
    )?;
    let proots = product::Roots {
        left: sr.clone(),
        right: mr.clone(),
        output: pr.clone(),
    };
    let pdata = product::Data {
        left: sd,
        right: md,
        output: pd.clone(),
    };
    let mask_proof = product::prove(
        &GraphBoundary,
        product::Version::Variables(tensor.num_variables()),
        tensor,
        &proots,
        &pdata,
        &vs,
        &ms,
    )?;
    let unshift = affine::prove(
        &GraphBoundary,
        affine::Version::Variables(tensor.num_variables()),
        tensor,
        &unshift_statement(&current_root, &pr),
        &[current_data.clone(), pd],
    )?;
    let masked_root = current_root.clone();
    let masked_data = current_data.clone();
    let mut current = masked;
    let mut layers = Vec::new();
    for bit in 0..width.trailing_zeros() as usize {
        let a: Vec<_> = (0..size).map(|i| current[i & !(1 << bit)]).collect();
        let b: Vec<_> = (0..size).map(|i| current[i | (1 << bit)]).collect();
        let w = bounded_max::compute(&a, &b, bounded_max::Config { bits: 60 })?;
        let (roots, data) = bounded_max::commit(tensor, &w)?;
        let proof = bounded_max::prove(
            &GraphBoundary,
            tensor,
            bounded_max::Config { bits: 60 },
            &roots,
            &data,
            &w,
        )?;
        let left = view::prove(
            &GraphBoundary,
            tensor,
            &current_root,
            &roots.columns[bounded_max::LEFT],
            &current_data,
            &data.columns[bounded_max::LEFT],
            bit,
            false,
            binding,
        )?;
        let right = view::prove(
            &GraphBoundary,
            tensor,
            &current_root,
            &roots.columns[bounded_max::RIGHT],
            &current_data,
            &data.columns[bounded_max::RIGHT],
            bit,
            true,
            binding,
        )?;
        current = w.columns[bounded_max::OUTPUT].clone();
        current_root = roots.columns[bounded_max::OUTPUT].clone();
        current_data = data.columns[bounded_max::OUTPUT].clone();
        layers.push(Layer {
            roots,
            proof,
            left,
            right,
        });
    }
    let maximum: Vec<_> = current.chunks_exact(width).map(|r| r[0]).collect();
    let max_s: Vec<_> = maximum.iter().copied().map(signed).collect();
    let (max_root, max_data) = rows
        .commit(&max_s, &mut rows.context())
        .map_err(|_| "maximum row commit")?;
    let bp = broadcast::prove(
        &GraphBoundary,
        rows,
        tensor,
        &max_root,
        &current_root,
        &max_data,
        &current_data,
        binding,
    )?;
    Ok((
        maximum,
        mr,
        MaximumProof {
            shifted: sr,
            product_root: pr,
            masked: masked_root,
            maximum: max_root,
            shift,
            mask: mask_proof,
            unshift,
            layers,
            broadcast: bp,
        },
        MaximumWitness {
            maximum: max_data,
            masked: masked_data,
        },
    ))
}
pub fn verify_maximum(
    rows: &Backend,
    tensor: &Backend,
    score_root: &Commitment,
    mask_root: &Commitment,
    binding: &[u8],
    p: &MaximumProof,
) -> Result<(), &'static str> {
    let (_, width) = shape(rows, tensor)?;
    if binding.is_empty() || p.layers.len() != width.trailing_zeros() as usize {
        return Err("maximum shape");
    }
    affine::verify(
        &GraphBoundary,
        affine::Version::Variables(tensor.num_variables()),
        tensor,
        &shift_statement(score_root, &p.shifted),
        &p.shift,
    )?;
    product::verify(
        &GraphBoundary,
        product::Version::Variables(tensor.num_variables()),
        tensor,
        &product::Roots {
            left: p.shifted.clone(),
            right: mask_root.clone(),
            output: p.product_root.clone(),
        },
        &p.mask,
    )?;
    affine::verify(
        &GraphBoundary,
        affine::Version::Variables(tensor.num_variables()),
        tensor,
        &unshift_statement(&p.masked, &p.product_root),
        &p.unshift,
    )?;
    let mut current = &p.masked;
    for (bit, layer) in p.layers.iter().enumerate() {
        if layer.roots.columns.len() != 9 {
            return Err("maximum layer shape");
        }
        bounded_max::verify(
            &GraphBoundary,
            tensor,
            bounded_max::Config { bits: 60 },
            &layer.roots,
            &layer.proof,
        )?;
        view::verify(
            &GraphBoundary,
            tensor,
            current,
            &layer.roots.columns[bounded_max::LEFT],
            bit,
            false,
            binding,
            &layer.left,
        )?;
        view::verify(
            &GraphBoundary,
            tensor,
            current,
            &layer.roots.columns[bounded_max::RIGHT],
            bit,
            true,
            binding,
            &layer.right,
        )?;
        current = &layer.roots.columns[bounded_max::OUTPUT];
    }
    broadcast::verify(
        &GraphBoundary,
        rows,
        tensor,
        &p.maximum,
        current,
        binding,
        &p.broadcast,
    )
}
