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
    prove_rows_precision(
        rows,
        tensor,
        values,
        value_root,
        value_data,
        mask,
        PROBABILITY_FRACTION_BITS,
        binding,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn prove_rows_precision(
    rows: &Backend,
    tensor: &Backend,
    values: &[i64],
    value_root: &Commitment,
    value_data: &ProverData,
    mask: &[i64],
    output_bits: u8,
    binding: &[u8],
) -> Result<(Vec<i64>, Vec<i64>, Commitment, RowsProof, RowsWitness), &'static str> {
    let (n, width) = shape(rows, tensor)?;
    let sum_bits = output_bits + width.trailing_zeros() as u8 + 1;
    let sum_max = 1i64 << (sum_bits - 1);
    if !(10..=20).contains(&output_bits)
        || binding.is_empty()
        || values.len() != n * width
        || mask.len() != values.len()
        || values
            .iter()
            .any(|&v| !(0..=(1 << output_bits)).contains(&v))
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
    verify_rows_precision(
        rows,
        tensor,
        value_root,
        mask_root,
        PROBABILITY_FRACTION_BITS,
        binding,
        p,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn verify_rows_precision(
    rows: &Backend,
    tensor: &Backend,
    value_root: &Commitment,
    mask_root: &Commitment,
    output_bits: u8,
    binding: &[u8],
    p: &RowsProof,
) -> Result<(), &'static str> {
    if !(10..=20).contains(&output_bits) {
        return Err("softmax output bits");
    }
    let (_, width) = shape(rows, tensor)?;
    let sum_bits = output_bits + width.trailing_zeros() as u8 + 1;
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

/// The row-sum and normalization-delta inputs stay virtual. Their four range
/// claims and the downstream consumer claim are merged and reduced to E/mask.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct VirtualRowsProof {
    low: range::VirtualProof,
    high: range::VirtualProof,
    normalization: Option<super::normalization::VirtualProof>,
    merge: Option<crate::claim::merge::Proof>,
    product: Option<product::PublicRightProof>,
    exp_opening: zkie_core::pcs::whir::Opening,
}
fn virtual_merge_context(
    tensor: &Backend,
    value_root: &Commitment,
    binding: &[u8],
) -> Result<zkie_core::pcs::whir::Context, &'static str> {
    use zkie_core::Transcript;
    if binding.is_empty() {
        return Err("softmax probability binding");
    }
    let mut c = tensor.context();
    c.append(b"zkie-softmax-all-row-claims-v3", binding);
    tensor
        .bind_commitment(value_root, &mut c)
        .map_err(|_| "softmax exp root")?;
    Ok(c)
}
fn range_binding(binding: &[u8], suffix: &[u8]) -> Result<Vec<u8>, &'static str> {
    if binding.is_empty() {
        return Err("softmax row binding");
    }
    let mut v = binding.to_vec();
    v.extend_from_slice(b"softmax-sum-range-virtual-v1");
    v.extend_from_slice(suffix);
    Ok(v)
}
fn route_claims(
    rows: &Backend,
    tensor: &Backend,
    consumer: &crate::Claim<Vec<Scalar>, Scalar>,
    sums: [zkie_core::protocols::multipoint::Evaluation; 4],
) -> Result<Vec<crate::Claim<Vec<Scalar>, Scalar>>, &'static str> {
    let mut claims = vec![consumer.clone()];
    for sum in sums {
        let p = row_sum::route_virtual_row_claim(rows, tensor, &sum)?;
        claims.push(crate::Claim {
            point: p.point,
            value: p.value,
        });
    }
    Ok(claims)
}
#[allow(clippy::too_many_arguments)]
pub fn prove_rows_virtual(
    rows: &Backend,
    tensor: &Backend,
    values: &[i64],
    value_root: &Commitment,
    value_data: &ProverData,
    mask: &[i64],
    public_at: impl Fn(usize) -> Scalar + Copy,
    active: crate::node::data_node::public_tensor::ActiveRows,
    tolerance: u32,
    output_bits: u8,
    binding: &[u8],
    consumer: &crate::Claim<Vec<Scalar>, Scalar>,
) -> Result<(Vec<i64>, VirtualRowsProof), &'static str> {
    let _scope = zkie_core::metrics::Scope::new("row-sum-normalization");
    let (n, width) = shape(rows, tensor)?;
    let sum_bits = output_bits + width.trailing_zeros() as u8 + 1;
    let sum_max = 1i64 << (sum_bits - 1);
    if binding.is_empty()
        || values.len() != n * width
        || mask.len() != values.len()
        || values
            .iter()
            .any(|&v| !(0..=(1 << output_bits)).contains(&v))
        || mask
            .iter()
            .enumerate()
            .any(|(i, &v)| (v != 0 && v != 1) || public_at(i) != Scalar::new(v as u64))
    {
        return Err("softmax row input");
    }
    let masked: Vec<i64> = values.iter().zip(mask).map(|(&v, &m)| v * m).collect();
    let sums: Vec<i64> = masked.chunks_exact(width).map(|x| x.iter().sum()).collect();
    let vs: Vec<_> = values.iter().map(|&v| Scalar::new(v as u64)).collect();
    let ps: Vec<_> = masked.iter().map(|&v| Scalar::new(v as u64)).collect();
    let (low, l) = range::prove_virtual_bound(
        &GraphBoundary,
        rows,
        &sums,
        0,
        sum_bits,
        &range_binding(binding, b"low")?,
    )?;
    let (high, h) = range::prove_virtual_bound(
        &GraphBoundary,
        rows,
        &sums,
        -(sum_max - 1),
        sum_bits,
        &range_binding(binding, b"high")?,
    )?;
    let (normalization, [nl, nh]) =
        super::normalization::prove_virtual(rows, active, tolerance, output_bits, &sums, binding)?;
    let claims = route_claims(rows, tensor, consumer, [l, h, nl, nh])?;
    let mut ctx = virtual_merge_context(tensor, value_root, binding)?;
    let (combined, merge) =
        crate::claim::merge::prove(&mut ctx, crate::plan::execution::Slot(0), &claims, &ps)?;
    let result = zkie_core::protocols::multipoint::Evaluation {
        point: combined.point,
        value: combined.value,
    };
    let (product, exp_claim) =
        product::prove_public_right(tensor, &vs, public_at, &result, binding)?;
    let map = zkie_core::protocols::tensor::axis_map::AxisMap::new(
        tensor.num_variables(),
        (0..tensor.num_variables()).collect(),
    )?;
    let (opened, exp_opening) = zkie_core::protocols::tensor::broadcast::prove_native(
        &GraphBoundary,
        tensor,
        zkie_core::protocols::opening::OpeningRole::Dynamic,
        value_root,
        value_data,
        &map,
        &exp_claim.point,
        binding,
    )?;
    if opened != exp_claim.value {
        return Err("softmax exp claim");
    }
    Ok((
        masked,
        VirtualRowsProof {
            low,
            high,
            normalization: Some(normalization),
            merge: Some(merge),
            product: Some(product),
            exp_opening,
        },
    ))
}
#[allow(clippy::too_many_arguments)]
pub fn verify_rows_virtual(
    rows: &Backend,
    tensor: &Backend,
    value_root: &Commitment,
    public_at: impl Fn(usize) -> Scalar + Copy,
    active: crate::node::data_node::public_tensor::ActiveRows,
    tolerance: u32,
    output_bits: u8,
    binding: &[u8],
    consumer: &crate::Claim<Vec<Scalar>, Scalar>,
    p: &VirtualRowsProof,
) -> Result<(), &'static str> {
    let _scope = zkie_core::metrics::Scope::new("row-sum-normalization");
    let (_, width) = shape(rows, tensor)?;
    let sum_bits = output_bits + width.trailing_zeros() as u8 + 1;
    let sum_max = 1i64 << (sum_bits - 1);
    let l = range::verify_virtual_bound(
        &GraphBoundary,
        rows,
        0,
        sum_bits,
        &p.low,
        &range_binding(binding, b"low")?,
    )?;
    let h = range::verify_virtual_bound(
        &GraphBoundary,
        rows,
        -(sum_max - 1),
        sum_bits,
        &p.high,
        &range_binding(binding, b"high")?,
    )?;
    let [nl, nh] = super::normalization::verify_virtual(
        rows,
        active,
        tolerance,
        output_bits,
        binding,
        p.normalization.as_ref().ok_or("missing normalization")?,
    )?;
    let claims = route_claims(rows, tensor, consumer, [l, h, nl, nh])?;
    let mut ctx = virtual_merge_context(tensor, value_root, binding)?;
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
    let exp_claim = product::verify_public_right(
        tensor,
        public_at,
        &result,
        binding,
        p.product.as_ref().ok_or("missing probability reduction")?,
    )?;
    let map = zkie_core::protocols::tensor::axis_map::AxisMap::new(
        tensor.num_variables(),
        (0..tensor.num_variables()).collect(),
    )?;
    zkie_core::protocols::tensor::broadcast::verify_native(
        &GraphBoundary,
        tensor,
        zkie_core::protocols::opening::OpeningRole::Dynamic,
        value_root,
        &map,
        &exp_claim.point,
        exp_claim.value,
        binding,
        &p.exp_opening,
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
    pub fn research_omit_normalization(&mut self) {
        self.normalization = None;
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
        let rows = backend(6);
        let tensor = backend(10);
        let rule = crate::node::data_node::public_tensor::CausalMask::new(3, 16, 12).unwrap();
        let active = crate::node::data_node::public_tensor::ActiveRows::new(3, 16, 12).unwrap();
        let values: Vec<i64> = (0..1024)
            .map(|i| {
                let q = (i / 16) % 16;
                (1i64 << PROBABILITY_FRACTION_BITS) / (q as i64 + 1)
            })
            .collect();
        let mask: Vec<i64> = (0..1024)
            .map(|i| i64::from(rule.value_at(i) == Scalar::new(1)))
            .collect();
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
        let (_, mut proof) = prove_rows_virtual(
            &rows,
            &tensor,
            &values,
            &root,
            &data,
            &mask,
            |i| rule.value_at(i),
            active,
            64,
            20,
            b"test-virtual-probability",
            &claim,
        )
        .unwrap();
        verify_rows_virtual(
            &rows,
            &tensor,
            &root,
            |i| rule.value_at(i),
            active,
            64,
            20,
            b"test-virtual-probability",
            &claim,
            &proof,
        )
        .unwrap();
        let wrong = crate::node::data_node::public_tensor::CausalMask::new(3, 16, 11).unwrap();
        assert!(verify_rows_virtual(
            &rows,
            &tensor,
            &root,
            |i| wrong.value_at(i),
            active,
            64,
            20,
            b"test-virtual-probability",
            &claim,
            &proof
        )
        .is_err());
        let mut bad = claim.clone();
        bad.value += Scalar::new(1);
        assert!(verify_rows_virtual(
            &rows,
            &tensor,
            &root,
            |i| rule.value_at(i),
            active,
            64,
            20,
            b"test-virtual-probability",
            &bad,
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
                |i| rule.value_at(i),
                active,
                64,
                20,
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
        proof.normalization = None;
        assert!(verify_rows_virtual(
            &rows,
            &tensor,
            &root,
            |i| rule.value_at(i),
            active,
            64,
            20,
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
            |i| rule.value_at(i),
            active,
            64,
            20,
            b"test-virtual-probability",
            &claim,
            &proof
        )
        .is_err());
    }
}

/// Collect native row range witnesses from the saved masked probabilities.
pub fn collect_virtual(
    rows: &Backend,
    tensor: &Backend,
    masked: &[i64],
    active: crate::node::data_node::public_tensor::ActiveRows,
    tolerance: u32,
    output_bits: u8,
    binding: &[u8],
) -> Result<(), &'static str> {
    let (n, width) = shape(rows, tensor)?;
    if masked.len() != n * width
        || masked
            .iter()
            .any(|&v| !(0..=1i64 << output_bits).contains(&v))
    {
        return Err("softmax preparation probabilities");
    }
    let sums: Vec<i64> = masked.chunks_exact(width).map(|x| x.iter().sum()).collect();
    let bits = output_bits + width.trailing_zeros() as u8 + 1;
    let max = 1i64 << (bits - 1);
    range::register_virtual_bound(rows, &sums, 0, bits, &range_binding(binding, b"low")?)?;
    range::register_virtual_bound(
        rows,
        &sums,
        -(max - 1),
        bits,
        &range_binding(binding, b"high")?,
    )?;
    super::normalization::collect_virtual(rows, active, tolerance, output_bits, &sums, binding)
}
