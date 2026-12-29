//! Tensor product reduction. Both operands produce claims; callers must
//! authenticate and range-constrain them against the same upstream data.
use super::BatchedMatMul;
use crate::node::data_node::GraphBoundary;
use zkie_core::pcs::whir::{Backend, Commitment, Scalar};
use zkie_core::protocols::arithmetic::matrix::{self, virtual_pair};

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    roots: Vec<Commitment>,
    products: Vec<virtual_pair::Proof>,
}
pub struct OperandClaims {
    pub left: Vec<virtual_pair::InputClaim>,
    pub right: Vec<virtual_pair::InputClaim>,
}
fn signed(v: i64) -> Scalar {
    if v < 0 {
        Scalar::new(0) - Scalar::new(v.unsigned_abs())
    } else {
        Scalar::new(v as u64)
    }
}
fn binding(base: &[u8], batch: usize) -> Result<Vec<u8>, &'static str> {
    if base.is_empty() {
        return Err("matmul binding");
    }
    let mut v = base.to_vec();
    v.extend_from_slice(&(batch as u64).to_le_bytes());
    Ok(v)
}
impl BatchedMatMul {
    fn shape(&self, b: &Backend) -> Result<matrix::Shape, &'static str> {
        let c = self.config();
        if !c.rows.is_power_of_two() || !c.inner.is_power_of_two() || !c.columns.is_power_of_two() {
            return Err("matmul proof shape");
        }
        let n = b.num_variables();
        let capacity = 1usize.checked_shl(n as u32).ok_or("matmul backend")?;
        if c.rows * c.columns > capacity
            || c.rows * c.inner > capacity
            || c.columns * c.inner > capacity
        {
            return Err("matmul backend shape");
        }
        Ok(matrix::Shape {
            rows: c.rows,
            inner: c.inner,
            columns: c.columns,
        })
    }
    pub fn prove(
        &self,
        b: &Backend,
        left: &[i64],
        right: &[i64],
        output: &[i64],
        base: &[u8],
    ) -> Result<(Proof, OperandClaims), &'static str> {
        let c = self.config();
        let shape = self.shape(b)?;
        if self.compute(left, right)? != output {
            return Err("matmul output");
        }
        let mut roots = Vec::new();
        let mut products = Vec::new();
        let mut lc = Vec::new();
        let mut rc = Vec::new();
        for i in 0..c.batches {
            let mut y = vec![Scalar::new(0); 1usize << b.num_variables()];
            for (a, &v) in y
                .iter_mut()
                .zip(&output[i * c.rows * c.columns..(i + 1) * c.rows * c.columns])
            {
                *a = signed(v);
            }
            let (root, data) = b
                .commit(&y, &mut b.context())
                .map_err(|_| "matmul output commit")?;
            let a: Vec<_> = left[i * c.rows * c.inner..(i + 1) * c.rows * c.inner]
                .iter()
                .copied()
                .map(signed)
                .collect();
            let d: Vec<_> = right[i * c.columns * c.inner..(i + 1) * c.columns * c.inner]
                .iter()
                .copied()
                .map(signed)
                .collect();
            let s = virtual_pair::Statement {
                shape,
                binding: binding(base, i)?,
                output: root.clone(),
            };
            let (p, l, r) = virtual_pair::prove(&GraphBoundary, b, &s, data, &a, &d)?;
            roots.push(root);
            products.push(p);
            lc.push(l);
            rc.push(r);
        }
        Ok((
            Proof { roots, products },
            OperandClaims {
                left: lc,
                right: rc,
            },
        ))
    }
    pub fn verify(
        &self,
        b: &Backend,
        output: &[i64],
        base: &[u8],
        proof: &Proof,
    ) -> Result<OperandClaims, &'static str> {
        let c = self.config();
        let shape = self.shape(b)?;
        if output.len() != c.batches * c.rows * c.columns
            || proof.roots.len() != c.batches
            || proof.products.len() != c.batches
        {
            return Err("matmul proof shape");
        }
        let mut lc = Vec::new();
        let mut rc = Vec::new();
        for i in 0..c.batches {
            let mut y = vec![Scalar::new(0); 1usize << b.num_variables()];
            for (a, &v) in y
                .iter_mut()
                .zip(&output[i * c.rows * c.columns..(i + 1) * c.rows * c.columns])
            {
                *a = signed(v);
            }
            let (root, _) = b
                .commit(&y, &mut b.context())
                .map_err(|_| "matmul output commit")?;
            if root != proof.roots[i] {
                return Err("matmul output root");
            }
            let s = virtual_pair::Statement {
                shape,
                binding: binding(base, i)?,
                output: root,
            };
            let (l, r) = virtual_pair::verify(&GraphBoundary, b, &s, &proof.products[i])?;
            lc.push(l);
            rc.push(r);
        }
        Ok(OperandClaims {
            left: lc,
            right: rc,
        })
    }
}

/// Separate range proofs for both virtual operands. The returned evaluation
/// claims must be authenticated against the actual upstream tensor slices.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct RangeProofs {
    roots: Vec<Commitment>,
    proofs: Vec<zkie_core::protocols::range::Proof>,
}
fn range_binding(base: &[u8], index: usize) -> Result<Vec<u8>, &'static str> {
    let mut b = binding(base, index)?;
    b.extend_from_slice(b"operand-range-v1");
    Ok(b)
}
impl BatchedMatMul {
    fn range_params(&self, width: u8) -> Result<i64, &'static str> {
        if width == 0 || width > 62 {
            return Err("matmul range width");
        }
        let min = -(1i64 << (width - 1));
        let max = -min - 1;
        let c = self.config();
        if c.left_range.min != min
            || c.left_range.max != max
            || c.right_range.min != min
            || c.right_range.max != max
        {
            return Err("matmul range config");
        }
        Ok(min)
    }
    pub fn prove_operand_ranges(
        &self,
        b: &Backend,
        left: &[i64],
        right: &[i64],
        base: &[u8],
        width: u8,
    ) -> Result<(RangeProofs, OperandClaims), &'static str> {
        let c = self.config();
        let min = self.range_params(width)?;
        let lanes = 1usize
            .checked_shl(b.num_variables() as u32)
            .ok_or("range shape")?;
        if c.rows * c.inner != lanes
            || c.columns * c.inner != lanes
            || left.len() != c.batches * lanes
            || right.len() != c.batches * lanes
        {
            return Err("range operand shape");
        }
        let mut roots = Vec::new();
        let mut proofs = Vec::new();
        let mut lc = Vec::new();
        let mut rc = Vec::new();
        for (side, all) in [left, right].into_iter().enumerate() {
            for batch in 0..c.batches {
                let values = &all[batch * lanes..(batch + 1) * lanes];
                let table: Vec<_> = values.iter().copied().map(signed).collect();
                let (root, data) = b
                    .commit(&table, &mut b.context())
                    .map_err(|_| "range operand commit")?;
                let bind = range_binding(base, side * c.batches + batch)?;
                let p = zkie_core::protocols::range::prove_bound(
                    &GraphBoundary,
                    b,
                    &root,
                    data,
                    values,
                    min,
                    width,
                    &bind,
                )?;
                let (point, value) =
                    zkie_core::protocols::range::bound_claim(b, &root, min, width, &p, &bind)?;
                let claim = virtual_pair::InputClaim { point, value };
                if side == 0 {
                    lc.push(claim)
                } else {
                    rc.push(claim)
                }
                roots.push(root);
                proofs.push(p);
            }
        }
        Ok((
            RangeProofs { roots, proofs },
            OperandClaims {
                left: lc,
                right: rc,
            },
        ))
    }
    pub fn verify_operand_ranges(
        &self,
        b: &Backend,
        base: &[u8],
        width: u8,
        proof: &RangeProofs,
    ) -> Result<OperandClaims, &'static str> {
        let c = self.config();
        let min = self.range_params(width)?;
        if proof.roots.len() != 2 * c.batches || proof.proofs.len() != 2 * c.batches {
            return Err("range proof count");
        }
        let mut lc = Vec::new();
        let mut rc = Vec::new();
        for i in 0..2 * c.batches {
            let bind = range_binding(base, i)?;
            let root = &proof.roots[i];
            let p = &proof.proofs[i];
            zkie_core::protocols::range::verify_bound(
                &GraphBoundary,
                b,
                root,
                min,
                width,
                p,
                &bind,
            )?;
            let (point, value) =
                zkie_core::protocols::range::bound_claim(b, root, min, width, p, &bind)?;
            let claim = virtual_pair::InputClaim { point, value };
            if i < c.batches {
                lc.push(claim)
            } else {
                rc.push(claim)
            }
        }
        Ok(OperandClaims {
            left: lc,
            right: rc,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::op_node::{batched_matmul::Config, linear::Range};
    use zkie_core::pcs::whir::Parameters;
    #[test]
    fn reduction_and_range_return_authenticated_obligations() {
        let range = Range { min: -8, max: 7 };
        let op = BatchedMatMul::new(Config {
            batches: 2,
            rows: 16,
            inner: 16,
            columns: 16,
            left_fraction_bits: 2,
            right_fraction_bits: 2,
            scale_down_bits: 3,
            left_range: range,
            right_range: range,
            range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
        })
        .unwrap();
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let x: Vec<i64> = (0..512).map(|i| (i % 15) as i64 - 7).collect();
        let y: Vec<i64> = (0..512).map(|i| ((i * 3) % 15) as i64 - 7).collect();
        let z = op.compute(&x, &y).unwrap();
        let (p, claims) = op.prove(&b, &x, &y, &z, b"sample-binding").unwrap();
        let got = op.verify(&b, &z, b"sample-binding", &p).unwrap();
        assert_eq!(claims.left, got.left);
        assert_eq!(claims.right, got.right);
        let (p, claims) = op
            .prove_operand_ranges(&b, &x, &y, b"sample-binding", 4)
            .unwrap();
        let got = op
            .verify_operand_ranges(&b, b"sample-binding", 4, &p)
            .unwrap();
        assert_eq!(claims.left, got.left);
        assert_eq!(claims.right, got.right);
        assert!(op
            .verify_operand_ranges(&b, b"wrong-binding", 4, &p)
            .is_err());
        let mut wrong = x;
        wrong[3] = 8;
        assert!(op
            .prove_operand_ranges(&b, &wrong, &y, b"sample-binding", 4)
            .is_err());
    }
}

#[cfg(feature = "research-test-hooks")]
impl Proof {
    pub fn omit_last_product(&mut self) {
        self.products.pop();
    }
    pub fn swap_first_two_products(&mut self) {
        if self.products.len() >= 2 {
            self.products.swap(0, 1);
        }
    }
}
#[cfg(feature = "research-test-hooks")]
impl RangeProofs {
    pub fn omit_last_range(&mut self) {
        self.proofs.pop();
    }
}

/// Tensor-wide contraction. Returned operands remain upstream obligations.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct TensorProof {
    root: Commitment,
    relation: zkie_core::protocols::arithmetic::einsum::Proof,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct TensorRangeProof {
    proofs: Vec<zkie_core::protocols::range::strategy::VirtualProof>,
}
#[cfg(feature = "research-test-hooks")]
impl TensorRangeProof {
    pub fn research_wrong_range(&mut self) {
        if let Some(p) = self.proofs.first_mut() {
            p.research_wrong_value();
        }
    }
}

impl TensorProof {
    /// Output commitment is an upstream claim for downstream consumers.
    pub fn output_root(&self) -> &Commitment {
        &self.root
    }
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct VirtualTensorProof {
    relation: zkie_core::protocols::arithmetic::einsum::VirtualProof,
}
#[cfg(feature = "research-test-hooks")]
impl VirtualTensorProof {
    pub fn research_wrong_left(&mut self) {
        self.relation.research_wrong_left();
    }
}
pub type TensorClaim = zkie_core::protocols::arithmetic::einsum::InputClaim;
impl BatchedMatMul {
    fn tensor_shape(
        &self,
    ) -> Result<zkie_core::protocols::arithmetic::einsum::Shape, &'static str> {
        let c = self.config();
        Ok(zkie_core::protocols::arithmetic::einsum::Shape {
            batches: c.batches,
            padded_batches: c
                .batches
                .checked_next_power_of_two()
                .ok_or("tensor batches")?,
            rows: c.rows,
            inner: c.inner,
            columns: c.columns,
        })
    }
    pub fn prove_tensor(
        &self,
        b: &Backend,
        left: &[i64],
        right: &[i64],
        output: &[i64],
        base: &[u8],
    ) -> Result<(TensorProof, TensorClaim, TensorClaim), &'static str> {
        if self.compute(left, right)? != output {
            return Err("tensor output");
        }
        let (proof, left_claim, right_claim, _) =
            self.prove_tensor_reusing_output(b, left, right, output, base)?;
        Ok((proof, left_claim, right_claim))
    }

    /// Preserve the output commitment data so a downstream consumer can reuse it.
    pub fn prove_tensor_reusing_output(
        &self,
        b: &Backend,
        left: &[i64],
        right: &[i64],
        output: &[i64],
        base: &[u8],
    ) -> Result<
        (
            TensorProof,
            TensorClaim,
            TensorClaim,
            zkie_core::pcs::whir::ProverData,
        ),
        &'static str,
    > {
        use zkie_core::protocols::arithmetic::einsum;
        let c = self.config();
        let sh = self.tensor_shape()?;
        if left.len() != c.batches * c.rows * c.inner
            || right.len() != c.batches * c.columns * c.inner
            || output.len() != c.batches * c.rows * c.columns
        {
            return Err("tensor output shape");
        }
        let mut y = vec![Scalar::new(0); sh.padded_batches * c.rows * c.columns];
        for (v, x) in y.iter_mut().zip(output) {
            *v = signed(*x);
        }
        let (root, data) = b
            .commit(&y, &mut b.context())
            .map_err(|_| "tensor output commit")?;
        let mut l = vec![Scalar::new(0); sh.padded_batches * c.rows * c.inner];
        let mut r = vec![Scalar::new(0); sh.padded_batches * c.columns * c.inner];
        for (v, x) in l.iter_mut().zip(left) {
            *v = signed(*x);
        }
        for (v, x) in r.iter_mut().zip(right) {
            *v = signed(*x);
        }
        let s = einsum::Statement {
            shape: sh,
            binding: base.to_vec(),
            output: root.clone(),
        };
        let (relation, a, d) = einsum::prove(&GraphBoundary, b, &s, data.clone(), &l, &r)?;
        Ok((TensorProof { root, relation }, a, d, data))
    }
    pub fn verify_tensor(
        &self,
        b: &Backend,
        output: &[i64],
        base: &[u8],
        p: &TensorProof,
    ) -> Result<(TensorClaim, TensorClaim), &'static str> {
        use zkie_core::protocols::arithmetic::einsum;
        let c = self.config();
        let sh = self.tensor_shape()?;
        if output.len() != c.batches * c.rows * c.columns {
            return Err("tensor output shape");
        }
        let mut y = vec![Scalar::new(0); sh.padded_batches * c.rows * c.columns];
        for (v, x) in y.iter_mut().zip(output) {
            *v = signed(*x);
        }
        let (root, _) = b
            .commit(&y, &mut b.context())
            .map_err(|_| "tensor output commit")?;
        if root != p.root {
            return Err("tensor output root");
        }
        let s = einsum::Statement {
            shape: sh,
            binding: base.to_vec(),
            output: root,
        };
        einsum::verify(&GraphBoundary, b, &s, &p.relation)
    }
    /// Evaluate a verifier-owned output tensor at a request-bound challenge.
    pub fn public_output_claim(
        &self,
        b: &Backend,
        output: &[i64],
        binding: &[u8],
    ) -> Result<TensorClaim, &'static str> {
        use zkie_core::Transcript;
        let c = self.config();
        let sh = self.tensor_shape()?;
        let n = sh
            .padded_batches
            .checked_mul(c.rows)
            .and_then(|v| v.checked_mul(c.columns))
            .ok_or("public tensor shape")?;
        if binding.is_empty()
            || output.len() != c.batches * c.rows * c.columns
            || (1usize.checked_shl(b.num_variables() as u32)) != Some(n)
        {
            return Err("public tensor shape");
        }
        let mut ctx = b.context();
        ctx.append(b"zkie-public-matmul-output-v1", binding);
        for v in [c.batches, sh.padded_batches, c.rows, c.inner, c.columns] {
            ctx.append(b"dimension", &(v as u64).to_le_bytes());
        }
        let point: Vec<_> = (0..b.num_variables())
            .map(|_| ctx.challenge(b"public-output-point"))
            .collect();
        let value = zkie_core::protocols::tensor::public::evaluate(&point, |i| {
            output.get(i).copied().map(signed).unwrap_or(Scalar::new(0))
        })?;
        Ok(TensorClaim { point, value })
    }
    /// Reduce a consumer output evaluation to the two input tensor claims.
    pub fn prove_tensor_virtual(
        &self,
        b: &Backend,
        left: &[i64],
        right: &[i64],
        output: &TensorClaim,
        binding: &[u8],
    ) -> Result<(VirtualTensorProof, TensorClaim, TensorClaim), &'static str> {
        let c = self.config();
        let sh = self.tensor_shape()?;
        if left.len() != c.batches * c.rows * c.inner
            || right.len() != c.batches * c.columns * c.inner
        {
            return Err("tensor input shape");
        }
        let mut l = vec![Scalar::new(0); sh.padded_batches * c.rows * c.inner];
        let mut r = vec![Scalar::new(0); sh.padded_batches * c.columns * c.inner];
        for (v, x) in l.iter_mut().zip(left) {
            *v = signed(*x);
        }
        for (v, x) in r.iter_mut().zip(right) {
            *v = signed(*x);
        }
        let (relation, a, d) = zkie_core::protocols::arithmetic::einsum::prove_virtual(
            b, sh, binding, output, &l, &r,
        )?;
        Ok((VirtualTensorProof { relation }, a, d))
    }
    pub fn verify_tensor_virtual(
        &self,
        b: &Backend,
        output: &TensorClaim,
        binding: &[u8],
        proof: &VirtualTensorProof,
    ) -> Result<(TensorClaim, TensorClaim), &'static str> {
        zkie_core::protocols::arithmetic::einsum::verify_virtual(
            b,
            self.tensor_shape()?,
            binding,
            output,
            &proof.relation,
        )
    }
    pub fn prove_tensor_ranges(
        &self,
        b: &Backend,
        left: &[i64],
        right: &[i64],
        base: &[u8],
        width: u8,
    ) -> Result<(TensorRangeProof, TensorClaim, TensorClaim), &'static str> {
        let c = self.config();
        let sh = self.tensor_shape()?;
        let min = self.range_params(width)?;
        if c.rows * c.inner * sh.padded_batches != (1usize << b.num_variables())
            || c.columns * c.inner * sh.padded_batches != (1usize << b.num_variables())
            || left.len() != c.batches * c.rows * c.inner
            || right.len() != c.batches * c.columns * c.inner
        {
            return Err("tensor range shape");
        }
        let mut proofs = Vec::new();
        let mut claims = Vec::new();
        for (i, source) in [left, right].into_iter().enumerate() {
            let mut values = vec![0i64; 1usize << b.num_variables()];
            values[..source.len()].copy_from_slice(source);
            let bind = range_binding(base, i)?;
            let (proof, claim) = self.config().range_strategy.prove_virtual(
                &GraphBoundary,
                b,
                &values,
                min,
                width,
                &bind,
            )?;
            proofs.push(proof);
            claims.push(TensorClaim {
                point: claim.point,
                value: claim.value,
            });
        }
        Ok((
            TensorRangeProof { proofs },
            claims.remove(0),
            claims.remove(0),
        ))
    }
    /// Verify a tensor output against an already bound commitment. The caller
    /// must route and close the corresponding downstream claim.
    pub fn verify_tensor_committed(
        &self,
        b: &Backend,
        expected: &Commitment,
        base: &[u8],
        p: &TensorProof,
    ) -> Result<(TensorClaim, TensorClaim), &'static str> {
        use zkie_core::protocols::arithmetic::einsum;
        if &p.root != expected {
            return Err("tensor output root");
        }
        let s = einsum::Statement {
            shape: self.tensor_shape()?,
            binding: base.to_vec(),
            output: p.root.clone(),
        };
        einsum::verify(&GraphBoundary, b, &s, &p.relation)
    }
    pub fn verify_tensor_ranges(
        &self,
        b: &Backend,
        base: &[u8],
        width: u8,
        p: &TensorRangeProof,
    ) -> Result<(TensorClaim, TensorClaim), &'static str> {
        let min = self.range_params(width)?;
        if p.proofs.len() != 2 {
            return Err("tensor range count");
        }
        let mut claims = Vec::new();
        for i in 0..2 {
            let bind = range_binding(base, i)?;
            let claim = self.config().range_strategy.verify_virtual(
                &GraphBoundary,
                b,
                min,
                width,
                &p.proofs[i],
                &bind,
            )?;
            claims.push(TensorClaim {
                point: claim.point,
                value: claim.value,
            });
        }
        Ok((claims.remove(0), claims.remove(0)))
    }
}

#[cfg(test)]
mod tensor_tests {
    use super::*;
    use crate::node::op_node::{batched_matmul::Config, linear::Range};
    use zkie_core::pcs::whir::Parameters;
    #[test]
    fn whole_tensor_and_range_claims() {
        let r = Range { min: -8, max: 7 };
        let op = BatchedMatMul::new(Config {
            batches: 3,
            rows: 16,
            inner: 16,
            columns: 16,
            left_fraction_bits: 2,
            right_fraction_bits: 2,
            scale_down_bits: 3,
            left_range: r,
            right_range: r,
            range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
        })
        .unwrap();
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 10,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let a: Vec<i64> = (0..768).map(|i| i % 15 - 7).collect();
        let d: Vec<i64> = (0..768).map(|i| i * 3 % 15 - 7).collect();
        let y = op.compute(&a, &d).unwrap();
        let (p, l, r) = op.prove_tensor(&b, &a, &d, &y, b"request").unwrap();
        let (vl, vr) = op.verify_tensor(&b, &y, b"request", &p).unwrap();
        assert_eq!((l, r), (vl, vr));
        let (p, l, r) = op.prove_tensor_ranges(&b, &a, &d, b"request", 4).unwrap();
        let (vl, vr) = op.verify_tensor_ranges(&b, b"request", 4, &p).unwrap();
        assert_eq!((l, r), (vl, vr));
        let mut bad = y;
        bad[0] += 1;
        assert!(op
            .verify_tensor(
                &b,
                &bad,
                b"request",
                &op.prove_tensor(&b, &a, &d, &op.compute(&a, &d).unwrap(), b"request")
                    .unwrap()
                    .0
            )
            .is_err());
    }
}

impl BatchedMatMul {
    pub fn collect_range_witnesses(
        &self,
        b: &Backend,
        left: &[i64],
        right: &[i64],
        binding: &[u8],
        width: u8,
    ) -> Result<(), &'static str> {
        let min = self.range_params(width)?;
        for (i, values) in [left, right].into_iter().enumerate() {
            if values.len() > 1usize << b.num_variables() {
                return Err("matmul preparation shape");
            }
            let mut padded = values.to_vec();
            padded.resize(1usize << b.num_variables(), 0);
            self.config().range_strategy.register_virtual(
                b,
                &padded,
                min,
                width,
                &range_binding(binding, i)?,
            )?;
        }
        Ok(())
    }
}
