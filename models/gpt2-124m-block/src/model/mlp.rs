//! First MLP projection composition using the general Linear direct relation.
use super::linear::Commitments;
use crate::config::{precision::LinearPrecision, Config as LnConfig};
use std::sync::Arc;
use zkie_core::pcs::whir::{Backend, Scalar};
use zkie_graph::node::op_node::linear::proof::DirectClaimProof;
use zkie_graph::node::op_node::linear::{Config, Linear, Range};
type Claim = zkie_graph::Claim<Vec<Scalar>, Scalar>;
pub(crate) struct Component {
    pub op: Linear,
    backend: Backend,
    weights: Vec<i64>,
    bias: Vec<i64>,
    padding_row: Vec<i64>,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct Proof {
    linear: Vec<DirectClaimProof>,
}
#[cfg(feature = "research-test-hooks")]
impl Proof {
    pub fn omit_relation(&mut self) {
        self.linear.pop();
    }
}
impl Component {
    pub fn padding_row(&self) -> &[i64] {
        &self.padding_row
    }

    pub fn new(
        tokens: usize,
        ln: LnConfig,
        precision: LinearPrecision,
        weights: Vec<i64>,
        bias: Vec<i64>,
        ln_beta: &[i64],
        source: &Backend,
    ) -> Result<Self, &'static str> {
        crate::config::validate_layer_norm(ln, ln_beta.len())?;
        let inputs = ln_beta.len();
        let outputs = bias.len();
        if inputs == 0
            || outputs == 0
            || weights.len() != inputs.checked_mul(outputs).ok_or("linear shape")?
            || u32::from(precision.input_fraction_bits) != ln.fy
            || precision
                .input_fraction_bits
                .checked_add(precision.weight_fraction_bits)
                != Some(precision.output_fraction_bits)
        {
            return Err("MLP shape or precision");
        }
        let shift = precision
            .output_fraction_bits
            .checked_sub(precision.bias_fraction_bits)
            .ok_or("bias precision")?;
        let factor = 1i128.checked_shl(u32::from(shift)).ok_or("bias scale")?;
        let bias: Vec<i64> = bias
            .iter()
            .map(|&b| {
                i128::from(b)
                    .checked_mul(factor)
                    .and_then(|v| i64::try_from(v).ok())
                    .ok_or("bias alignment overflow")
            })
            .collect::<Result<_, _>>()?;
        let range = |x: &[i64]| Range {
            min: *x.iter().min().unwrap(),
            max: *x.iter().max().unwrap(),
        };
        let bound = crate::config::output_limit(ln);
        let op = Linear::new_with_static_parameters(
            Config {
                rows: tokens,
                input_features: inputs,
                output_features: outputs,
                input_fraction_bits: precision.input_fraction_bits,
                weight_fraction_bits: precision.weight_fraction_bits,
                output_fraction_bits: precision.output_fraction_bits,
                quality_budget_numerator: precision.quality_budget_numerator,
                quality_budget_denominator: precision.quality_budget_denominator,
                input: Range {
                    min: -bound,
                    max: bound,
                },
                weight: range(&weights),
                bias: range(&bias),
            },
            &weights,
            &bias,
        )?;
        // A zero padded residual passes through LN as beta. This authenticated
        // static row is used only to reconstruct the unmasked Linear polynomial.
        let padding_row = (0..outputs)
            .map(|j| {
                let mut v = i128::from(bias[j]);
                for (i, &x) in ln_beta.iter().enumerate() {
                    if x < -bound || x > bound {
                        return Err("LN padding bound");
                    }
                    v = v
                        .checked_add(i128::from(x) * i128::from(weights[i * outputs + j]))
                        .ok_or("padding overflow")?;
                }
                i64::try_from(v).map_err(|_| "padding overflow")
            })
            .collect::<Result<Vec<_>, _>>()?;
        let backend = source
            .with_num_variables(crate::config::BACKEND_VARIABLES)
            .map_err(|_| "MLP backend")?;
        Ok(Self {
            op,
            backend,
            weights,
            bias,
            padding_row,
        })
    }
    pub fn commit(&self) -> Result<Commitments, &'static str> {
        let _scope = zkie_core::metrics::Scope::new("static-mlp-projection");
        let w = Arc::new(self.op.commit_weights(&self.backend, &self.weights)?);
        let b = self.op.commit_bias(&self.backend, &self.bias)?;
        Ok(Commitments {
            weights: w.roots.clone(),
            bias: b.roots.clone(),
            weight_data: Some(w),
            bias_data: Some(b),
        })
    }
    pub fn check_static(&self, c: &Commitments) -> Result<(), &'static str> {
        let _scope = zkie_core::metrics::Scope::new("verify-mlp-static");
        let w = self.op.commit_weights(&self.backend, &self.weights)?;
        let b = self.op.commit_bias(&self.backend, &self.bias)?;
        if w.roots != c.weights || b.roots != c.bias {
            return Err("MLP static commitment");
        }
        Ok(())
    }
    pub fn compute(&self, input: &[Vec<i64>], valid: usize) -> Result<Vec<i64>, &'static str> {
        let c = self.op.config();
        if input.len() != c.rows
            || input.iter().any(|r| r.len() != c.input_features)
            || valid == 0
            || valid > c.rows
        {
            return Err("MLP input shape");
        }
        let mut y = self
            .op
            .compute_with_view(
                c.rows,
                c.input_features,
                |r, f| input[r][f],
                &self.weights,
                &self.bias,
            )?
            .0;
        y[valid * c.output_features..].fill(0);
        Ok(y)
    }
    pub fn internal_output(&self, output: &[i64], valid: usize) -> Result<Vec<i64>, &'static str> {
        let c = self.op.config();
        if valid == 0
            || valid > c.rows
            || output.len() != c.rows * c.output_features
            || output[valid * c.output_features..].iter().any(|&v| v != 0)
        {
            return Err("MLP output padding");
        }
        let mut internal = output.to_vec();
        for r in internal[valid * c.output_features..].chunks_exact_mut(c.output_features) {
            r.copy_from_slice(&self.padding_row);
        }
        Ok(internal)
    }
    fn inputs(&self, input: &[Vec<i64>]) -> Result<Vec<Vec<Scalar>>, &'static str> {
        let c = self.op.config();
        let chunk = 1usize << crate::config::INPUT_CHUNK_BITS;
        if input.len() != c.rows
            || input.iter().any(|r| r.len() != c.input_features)
            || c.input_features % chunk != 0
        {
            return Err("MLP input layout");
        }
        Ok((0..c.input_features / chunk)
            .map(|n| {
                input
                    .iter()
                    .flat_map(|r| {
                        r[n * chunk..(n + 1) * chunk]
                            .iter()
                            .copied()
                            .map(zkie_core::protocols::range::signed)
                    })
                    .collect()
            })
            .collect())
    }
    pub fn prove(
        &self,
        c: &Commitments,
        input: &[Vec<i64>],
        output: &[i64],
        valid: usize,
        binding: &[u8],
    ) -> Result<(Proof, Vec<Vec<Claim>>), &'static str> {
        let _scope = zkie_core::metrics::Scope::new("mlp-projection");
        let internal = self.internal_output(output, valid)?;
        let inputs = self.inputs(input)?;
        let mut all = vec![Vec::new(); inputs.len()];
        let mut proofs = Vec::new();
        if c.weights.is_empty() || c.weights.len() != c.bias.len() {
            return Err("MLP static chunks");
        }
        for chunk in 0..c.weights.len() {
            let claim = self
                .op
                .public_output_claim(&self.backend, &internal, binding, chunk)?;
            let (proof, claims) = self.op.prove_direct_claim(
                &self.backend,
                c.weight_data.as_ref().ok_or("MLP weights")?,
                c.bias_data.as_ref().ok_or("MLP bias")?,
                binding,
                crate::config::INPUT_CHUNK_BITS,
                &inputs,
                &claim,
            )?;
            if claims.len() != all.len() {
                return Err("MLP input claims");
            }
            for (dst, claim) in all.iter_mut().zip(claims) {
                dst.push(claim);
            }
            proofs.push(proof);
        }
        Ok((Proof { linear: proofs }, all))
    }
    pub fn verify(
        &self,
        c: &Commitments,
        output: &[i64],
        valid: usize,
        binding: &[u8],
        proof: &Proof,
    ) -> Result<Vec<Vec<Claim>>, &'static str> {
        let _scope = zkie_core::metrics::Scope::new("mlp-projection");
        let internal = self.internal_output(output, valid)?;
        if c.weights.is_empty()
            || proof.linear.len() != c.weights.len()
            || c.weights.len() != c.bias.len()
        {
            return Err("MLP relation count");
        }
        let mut all = vec![
            Vec::new();
            self.op.config().input_features
                / (1usize << crate::config::INPUT_CHUNK_BITS)
        ];
        for (chunk, p) in proof.linear.iter().enumerate() {
            let claim = self
                .op
                .public_output_claim(&self.backend, &internal, binding, chunk)?;
            let claims = self.op.verify_direct_claim(
                &self.backend,
                &c.weights,
                &c.bias,
                binding,
                crate::config::INPUT_CHUNK_BITS,
                &claim,
                p,
            )?;
            if claims.len() != all.len() {
                return Err("MLP input claims");
            }
            for (dst, claim) in all.iter_mut().zip(claims) {
                dst.push(claim);
            }
        }
        Ok(all)
    }
    pub fn prove_claims(
        &self,
        c: &Commitments,
        input: &[Vec<i64>],
        external: &[zkie_graph::node::op_node::linear::proof::OutputClaim],
        binding: &[u8],
    ) -> Result<(Proof, Vec<Vec<Claim>>), &'static str> {
        let _scope = zkie_core::metrics::Scope::new("mlp-projection");
        if external.len() != c.weights.len() {
            return Err("MLP output claim count");
        }
        let inputs = self.inputs(input)?;
        let mut all = vec![Vec::new(); inputs.len()];
        let mut proofs = Vec::new();
        if c.weights.is_empty() || c.weights.len() != c.bias.len() {
            return Err("MLP static chunks");
        }
        for chunk in 0..c.weights.len() {
            let claim = &external[chunk];
            if claim.chunk != chunk {
                return Err("MLP output claim chunk");
            }
            let (proof, claims) = self.op.prove_direct_claim(
                &self.backend,
                c.weight_data.as_ref().ok_or("MLP weights")?,
                c.bias_data.as_ref().ok_or("MLP bias")?,
                binding,
                crate::config::INPUT_CHUNK_BITS,
                &inputs,
                &claim,
            )?;
            if claims.len() != all.len() {
                return Err("MLP input claims");
            }
            for (dst, claim) in all.iter_mut().zip(claims) {
                dst.push(claim);
            }
            proofs.push(proof);
        }
        Ok((Proof { linear: proofs }, all))
    }
    pub fn verify_claims(
        &self,
        c: &Commitments,
        external: &[zkie_graph::node::op_node::linear::proof::OutputClaim],
        binding: &[u8],
        proof: &Proof,
    ) -> Result<Vec<Vec<Claim>>, &'static str> {
        let _scope = zkie_core::metrics::Scope::new("mlp-projection");
        if external.len() != c.weights.len() {
            return Err("MLP output claim count");
        }
        if c.weights.is_empty()
            || proof.linear.len() != c.weights.len()
            || c.weights.len() != c.bias.len()
        {
            return Err("MLP relation count");
        }
        let mut all = vec![
            Vec::new();
            self.op.config().input_features
                / (1usize << crate::config::INPUT_CHUNK_BITS)
        ];
        for (chunk, p) in proof.linear.iter().enumerate() {
            let claim = &external[chunk];
            if claim.chunk != chunk {
                return Err("MLP output claim chunk");
            }
            let claims = self.op.verify_direct_claim(
                &self.backend,
                &c.weights,
                &c.bias,
                binding,
                crate::config::INPUT_CHUNK_BITS,
                &claim,
                p,
            )?;
            if claims.len() != all.len() {
                return Err("MLP input claims");
            }
            for (dst, claim) in all.iter_mut().zip(claims) {
                dst.push(claim);
            }
        }
        Ok(all)
    }
}

#[cfg(test)]
mod tests;
