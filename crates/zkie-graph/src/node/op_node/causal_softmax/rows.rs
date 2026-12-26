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

/// Probability is an uncommitted intermediate: both consumers' claims are
/// merged and routed through the pointwise producer before they can close.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct VirtualRowsProof {
    sums: Commitment,
    sum: row_sum::VirtualProof,
    merge: Option<crate::claim::merge::Proof>,
    product: Option<product::VirtualProof>,
    low: range::Proof,
    high: range::Proof,
}
impl VirtualRowsProof {
    pub fn sums_root(&self) -> &Commitment {
        &self.sums
    }
}
pub struct VirtualRowsWitness {
    pub sums: ProverData,
}
fn virtual_merge_context(
    tensor: &Backend,
    value_root: &Commitment,
    mask_root: &Commitment,
    sums_root: &Commitment,
    binding: &[u8],
) -> Result<zkie_core::pcs::whir::Context, &'static str> {
    use zkie_core::Transcript;
    if binding.is_empty() {
        return Err("softmax probability binding");
    }
    let mut c = tensor.context();
    c.append(b"zkie-softmax-probability-merge-v1", binding);
    for r in [value_root, mask_root, sums_root] {
        tensor
            .bind_commitment(r, &mut c)
            .map_err(|_| "softmax probability root")?;
    }
    Ok(c)
}
#[allow(clippy::too_many_arguments)]
pub fn prove_rows_virtual(
    rows: &Backend,
    tensor: &Backend,
    values: &[i64],
    value_root: &Commitment,
    value_data: &ProverData,
    mask: &[i64],
    binding: &[u8],
    consumer: &crate::Claim<Vec<Scalar>, Scalar>,
) -> Result<
    (
        Vec<i64>,
        Vec<i64>,
        Commitment,
        VirtualRowsProof,
        VirtualRowsWitness,
    ),
    &'static str,
> {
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
    let (sums_root, sums_data) = rows
        .commit(&ss, &mut rows.context())
        .map_err(|_| "sums commit")?;
    let (sum, row_claim) = row_sum::prove_virtual(
        &GraphBoundary,
        rows,
        tensor,
        &sums_root,
        &sums_data,
        binding,
    )?;
    let claims = [
        consumer.clone(),
        crate::Claim {
            point: row_claim.point,
            value: row_claim.value,
        },
    ];
    let mut ctx = virtual_merge_context(tensor, value_root, &mask_root, &sums_root, binding)?;
    let (combined, merge) =
        crate::claim::merge::prove(&mut ctx, crate::plan::execution::Slot(0), &claims, &ps)?;
    let result = zkie_core::protocols::multipoint::Evaluation {
        point: combined.point,
        value: combined.value,
    };
    let product = product::prove_virtual(
        &GraphBoundary,
        tensor,
        value_root,
        &mask_root,
        value_data,
        &mask_data,
        &vs,
        &ms,
        &result,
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
        VirtualRowsProof {
            sums: sums_root,
            sum,
            merge: Some(merge),
            product: Some(product),
            low,
            high,
        },
        VirtualRowsWitness { sums: sums_data },
    ))
}
pub fn verify_rows_virtual(
    rows: &Backend,
    tensor: &Backend,
    value_root: &Commitment,
    mask_root: &Commitment,
    binding: &[u8],
    consumer: &crate::Claim<Vec<Scalar>, Scalar>,
    p: &VirtualRowsProof,
) -> Result<(), &'static str> {
    let (_, width) = shape(rows, tensor)?;
    let sum_bits = PROBABILITY_FRACTION_BITS + width.trailing_zeros() as u8 + 1;
    let sum_max = 1i64 << (sum_bits - 1);
    let row_claim =
        row_sum::verify_virtual(&GraphBoundary, rows, tensor, &p.sums, binding, &p.sum)?;
    let claims = [
        consumer.clone(),
        crate::Claim {
            point: row_claim.point,
            value: row_claim.value,
        },
    ];
    let mut ctx = virtual_merge_context(tensor, value_root, mask_root, &p.sums, binding)?;
    let combined = crate::claim::merge::verify(
        &mut ctx,
        crate::plan::execution::Slot(0),
        &claims,
        p.merge.as_ref().ok_or("missing probability merge")?,
    )?;
    let result = zkie_core::protocols::multipoint::Evaluation {
        point: combined.point,
        value: combined.value,
    };
    product::verify_virtual(
        &GraphBoundary,
        tensor,
        value_root,
        mask_root,
        &result,
        binding,
        p.product.as_ref().ok_or("missing probability reduction")?,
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

#[cfg(feature = "research-test-hooks")]
impl VirtualRowsProof {
    pub fn research_wrong_merge(&mut self) {
        if let Some(p) = self.merge.as_mut() {
            p.research_shift_result(Scalar::new(1));
        }
    }
    pub fn research_omit_merge(&mut self) {
        self.merge = None;
    }
    pub fn research_omit_reduction(&mut self) {
        self.product = None;
    }
}

#[cfg(test)]
mod virtual_tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    fn evaluate(table: &[Scalar], point: &[Scalar]) -> Scalar {
        table
            .iter()
            .enumerate()
            .fold(Scalar::new(0), |sum, (i, value)| {
                let eq = point
                    .iter()
                    .enumerate()
                    .fold(Scalar::new(1), |w, (bit, x)| {
                        w * if (i >> bit) & 1 == 0 {
                            Scalar::new(1) - *x
                        } else {
                            *x
                        }
                    });
                sum + *value * eq
            })
    }
    #[test]
    fn virtual_probability_claim_is_merged_and_reduced() {
        let backend = |n| {
            crate::test_support::backend(Parameters {
                version: 1,
                num_variables: n,
                security_bits: 32,
                pow_bits: 10,
            })
            .unwrap()
        };
        let rows = backend(8);
        let tensor = backend(10);
        let values: Vec<i64> = (0..1024).map(|i| (i % 23 + 1) as i64).collect();
        let mask: Vec<i64> = (0..1024).map(|i| i64::from(i % 4 != 0)).collect();
        let fields: Vec<_> = values.iter().map(|&v| Scalar::new(v as u64)).collect();
        let (root, data) = tensor.commit(&fields, &mut tensor.context()).unwrap();
        let masked: Vec<_> = values
            .iter()
            .zip(&mask)
            .map(|(&v, &m)| Scalar::new((v * m) as u64))
            .collect();
        let point = vec![Scalar::new(3); 10];
        let claim = crate::Claim {
            value: evaluate(&masked, &point),
            point,
        };
        let (_, _, mr, mut proof, _) = prove_rows_virtual(
            &rows,
            &tensor,
            &values,
            &root,
            &data,
            &mask,
            b"test-virtual-probability",
            &claim,
        )
        .unwrap();
        verify_rows_virtual(
            &rows,
            &tensor,
            &root,
            &mr,
            b"test-virtual-probability",
            &claim,
            &proof,
        )
        .unwrap();
        let mut bad_claim = claim.clone();
        bad_claim.value += Scalar::new(1);
        assert!(verify_rows_virtual(
            &rows,
            &tensor,
            &root,
            &mr,
            b"test-virtual-probability",
            &bad_claim,
            &proof
        )
        .is_err());
        #[cfg(feature = "research-test-hooks")]
        {
            proof
                .merge
                .as_mut()
                .unwrap()
                .research_shift_result(Scalar::new(1));
            assert!(verify_rows_virtual(
                &rows,
                &tensor,
                &root,
                &mr,
                b"test-virtual-probability",
                &claim,
                &proof
            )
            .is_err());
            proof
                .merge
                .as_mut()
                .unwrap()
                .research_shift_result(Scalar::new(0) - Scalar::new(1));
        }
        proof.product = None;
        assert!(verify_rows_virtual(
            &rows,
            &tensor,
            &root,
            &mr,
            b"test-virtual-probability",
            &claim,
            &proof
        )
        .is_err());
        proof.merge = None;
        assert!(verify_rows_virtual(
            &rows,
            &tensor,
            &root,
            &mr,
            b"test-virtual-probability",
            &claim,
            &proof
        )
        .is_err());
    }
}
