//! Masking and row summation for Softmax. The public mask root and input
//! root must be bound to the model, and row-sum claims require further use.
use super::PROBABILITY_FRACTION_BITS;
use crate::node::data_node::GraphBoundary;
use zkie_core::pcs::whir::{Backend, Commitment, ProverData, Scalar};
use zkie_core::protocols::{arithmetic::pointwise_product as product, range, row_sum};

#[derive(serde::Serialize, serde::Deserialize)]
pub struct RowsProof {
    masked: Commitment,
    sums: Commitment,
    product: product::Proof,
    sum: row_sum::Proof,
    low: range::Proof,
    high: range::Proof,
}
impl RowsProof {
    pub fn masked_root(&self) -> &Commitment {
        &self.masked
    }
    pub fn sums_root(&self) -> &Commitment {
        &self.sums
    }
}
pub struct RowsWitness {
    pub masked: ProverData,
    pub sums: ProverData,
}
fn shape(rows: &Backend, tensor: &Backend) -> Result<(usize, usize), &'static str> {
    let rb = rows.num_variables();
    let tb = tensor.num_variables();
    let bits = tb.checked_sub(rb).ok_or("softmax row shape")?;
    if usize::from(PROBABILITY_FRACTION_BITS) + bits + 1 > 62 {
        return Err("softmax row width");
    }
    Ok((
        1usize.checked_shl(rb as u32).ok_or("softmax row shape")?,
        1usize << bits,
    ))
}
#[allow(clippy::too_many_arguments)]
pub fn prove_rows(
    rows: &Backend,
    tensor: &Backend,
    values: &[i64],
    value_root: &Commitment,
    value_data: &ProverData,
    mask: &[i64],
    binding: &[u8],
) -> Result<(Vec<i64>, Vec<i64>, Commitment, RowsProof, RowsWitness), &'static str> {
    let (n, width) = shape(rows, tensor)?;
    let sum_bits = PROBABILITY_FRACTION_BITS + width.trailing_zeros() as u8 + 1;
    let sum_max = 1i64 << (sum_bits - 1);
    if binding.is_empty()
        || values.len() != n * width
        || mask.len() != values.len()
        || values
            .iter()
            .any(|&v| !(0..=(1 << PROBABILITY_FRACTION_BITS)).contains(&v))
        || mask.iter().any(|&v| v != 0 && v != 1)
    {
        return Err("softmax row input");
    }
    let masked: Vec<i64> = values.iter().zip(mask).map(|(&v, &m)| v * m).collect();
    let sums: Vec<i64> = masked.chunks_exact(width).map(|x| x.iter().sum()).collect();
    let ms: Vec<_> = mask.iter().map(|&v| Scalar::new(v as u64)).collect();
    let vs: Vec<_> = values.iter().map(|&v| Scalar::new(v as u64)).collect();
    let ps: Vec<_> = masked.iter().map(|&v| Scalar::new(v as u64)).collect();
    let ss: Vec<_> = sums.iter().map(|&v| Scalar::new(v as u64)).collect();
    let (mask_root, mask_data) = tensor
        .commit(&ms, &mut tensor.context())
        .map_err(|_| "mask commit")?;
    let (masked_root, masked_data) = tensor
        .commit(&ps, &mut tensor.context())
        .map_err(|_| "masked commit")?;
    let (sums_root, sums_data) = rows
        .commit(&ss, &mut rows.context())
        .map_err(|_| "sums commit")?;
    let roots = product::Roots {
        left: value_root.clone(),
        right: mask_root.clone(),
        output: masked_root.clone(),
    };
    let data = product::Data {
        left: value_data.clone(),
        right: mask_data,
        output: masked_data.clone(),
    };
    let product = product::prove(
        &GraphBoundary,
        product::Version::Variables(tensor.num_variables()),
        tensor,
        &roots,
        &data,
        &vs,
        &ms,
    )?;
    let sum = row_sum::prove(
        &GraphBoundary,
        rows,
        tensor,
        &sums_root,
        &masked_root,
        &sums_data,
        &masked_data,
        binding,
    )?;
    let low = range::prove(
        &GraphBoundary,
        rows,
        &sums_root,
        sums_data.clone(),
        &sums,
        0,
        sum_bits,
    )?;
    let high = range::prove(
        &GraphBoundary,
        rows,
        &sums_root,
        sums_data.clone(),
        &sums,
        -(sum_max - 1),
        sum_bits,
    )?;
    Ok((
        masked,
        sums,
        mask_root,
        RowsProof {
            masked: masked_root,
            sums: sums_root,
            product,
            sum,
            low,
            high,
        },
        RowsWitness {
            masked: masked_data,
            sums: sums_data,
        },
    ))
}
pub fn verify_rows(
    rows: &Backend,
    tensor: &Backend,
    value_root: &Commitment,
    mask_root: &Commitment,
    binding: &[u8],
    p: &RowsProof,
) -> Result<(), &'static str> {
    let (_, width) = shape(rows, tensor)?;
    let sum_bits = PROBABILITY_FRACTION_BITS + width.trailing_zeros() as u8 + 1;
    let sum_max = 1i64 << (sum_bits - 1);
    let roots = product::Roots {
        left: value_root.clone(),
        right: mask_root.clone(),
        output: p.masked.clone(),
    };
    product::verify(
        &GraphBoundary,
        product::Version::Variables(tensor.num_variables()),
        tensor,
        &roots,
        &p.product,
    )?;
    row_sum::verify(
        &GraphBoundary,
        rows,
        tensor,
        &p.sums,
        &p.masked,
        binding,
        &p.sum,
    )?;
    range::verify(&GraphBoundary, rows, &p.sums, 0, sum_bits, &p.low)?;
    range::verify(
        &GraphBoundary,
        rows,
        &p.sums,
        -(sum_max - 1),
        sum_bits,
        &p.high,
    )
}
