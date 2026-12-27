//! Experimental fused integer LayerNorm relation graph.
//!
//! The caller must authenticate the input/output/static roots, bind incoming
//! residual claims, enforce valid-row masking, freeze the complete config,
//! and route every terminal claim. This graph alone is not a Model proof.
use super::{bounded_epsilon, bounded_mean};
use crate::{
    builder::Builder,
    plan::{execution::Slot, runtime::Plan},
};
use zkie_core::{
    pcs::whir::Scalar,
    protocols::division::{constant_divisor, constant_floor, wide_floor},
};

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct Config {
    pub chunks: usize,
    pub feature_bits: u8,
    pub token_bits: u8,
    pub division: wide_floor::Config,
    pub epsilon: bounded_epsilon::Config,
    pub output_floor: constant_floor::Config,
    pub input_fraction_bits: u8,
    pub normalized_fraction_bits: u8,
    pub weight_fraction_bits: u8,
    pub weight_bits: u8,
    pub output_bits: u8,
    pub mean_bits: u8,
    pub normalization_tolerance: u64,
}
pub struct FusedPlan {
    pub config: Config,
    pub plan: Plan,
    pub inputs: Vec<Slot>,
    pub outputs: Vec<Slot>,
    pub gammas: Vec<Slot>,
    pub betas: Vec<Slot>,
    pub mean: Slot,
    pub divisor: Slot,
    pub correction: Slot,
    pub root: Slot,
}
impl FusedPlan {
    /// Canonical verifier-owned identity; the enclosing Model must bind this.
    pub fn frozen_identity(&self) -> Result<[u8; 32], &'static str> {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(b"zkie-fused-ln2-instance-v1");
        let configuration =
            bincode::serialize(&self.config).map_err(|_| "fused config encoding")?;
        let topology = self.plan.topology_bytes()?;
        let relations = self.plan.relation_versions()?;
        for bytes in [&configuration, &topology, &relations] {
            h.update((bytes.len() as u64).to_le_bytes());
            h.update(bytes);
        }
        Ok(h.finalize().into())
    }
}
fn magnitude(min: i64, bits: u8) -> Result<u128, &'static str> {
    if bits == 0 || bits > 62 {
        return Err("width");
    }
    let lo = min as i128;
    let hi = lo + (1i128 << bits) - 1;
    Ok(lo.unsigned_abs().max(hi.unsigned_abs()))
}
impl Config {
    pub fn validate(self) -> Result<(), &'static str> {
        self.division.validate()?;
        self.epsilon.validate()?;
        self.output_floor.validate()?;
        if self.chunks == 0
            || self.feature_bits == 0
            || self.feature_bits > 16
            || self.token_bits > 12
            || self.weight_bits < 2
            || self.weight_bits > 30
            || self.output_bits < 2
            || self.output_bits > 30
            || self.mean_bits < 2
            || self.mean_bits > 60
        {
            return Err("fused shape or width");
        }
        let features = self
            .chunks
            .checked_mul(1usize << self.feature_bits)
            .ok_or("features")?;
        if features != self.epsilon.features
            || self
                .input_fraction_bits
                .checked_sub(self.epsilon.divisor_fraction_bits)
                != Some(self.normalized_fraction_bits)
            || self.normalized_fraction_bits.checked_mul(2)
                != Some(self.epsilon.output_fraction_bits)
            || self.output_floor.shift != self.weight_fraction_bits
            || self.epsilon.output_fraction_bits >= 60
        {
            return Err("fused precision");
        }
        if self.division.denominator_max as u128 >= (1u128 << self.epsilon.divisor_bits) {
            return Err("divisor width");
        }
        if self.division.denominator_max >= (3i64 << 44)
            || magnitude(self.division.quotient_min, self.division.quotient_bits)? > (1u128 << 17)
        {
            return Err("fused division range");
        }
        if self.normalization_tolerance == 0 || self.normalization_tolerance >= (1 << 29) {
            return Err("normalization tolerance");
        }
        let prod_max = magnitude(self.division.quotient_min, self.division.quotient_bits)?
            .checked_mul(1u128 << (self.weight_bits - 1))
            .ok_or("weight product")?;
        let n_min = self.output_floor.numerator_min as i128;
        let n_max = n_min + (1i128 << self.output_floor.numerator_bits) - 1;
        if -(prod_max as i128) < n_min || prod_max as i128 > n_max {
            return Err("output product range");
        }
        let diff = magnitude(
            self.output_floor.quotient_min,
            self.output_floor.quotient_bits,
        )? + (1u128 << (self.weight_bits - 1))
            + (1u128 << (self.output_bits - 1));
        let center = ((1u128 << 64) - (1u128 << 32)) / 2;
        let hi_bits = (64 - self.epsilon.constant.leading_zeros()) as u8 - self.epsilon.limb_bits;
        let hi_product_bits =
            self.epsilon.correction_bits + (self.epsilon.divisor_bits - self.epsilon.limb_bits) + 1;
        let guard_bound = (1u128 << (hi_product_bits - hi_bits))
            .checked_add(16)
            .ok_or("guard capacity")?;
        if diff
            .checked_mul(diff)
            .and_then(|v| v.checked_mul(self.chunks as u128))
            .and_then(|v| v.checked_add(guard_bound))
            .ok_or("output capacity")?
            >= center
        {
            return Err("output capacity");
        }
        let z = magnitude(self.division.quotient_min, self.division.quotient_bits)?;
        let shift = 2 * self.epsilon.correction_fraction_bits - self.epsilon.output_fraction_bits;
        let epsilon_bound = 1u128 << (2 * self.epsilon.correction_bits - shift);
        let target = (features as u128)
            .checked_mul(1u128 << self.epsilon.output_fraction_bits)
            .ok_or("normalization capacity")?;
        let bound = z
            .checked_mul(z)
            .and_then(|v| v.checked_mul(features as u128))
            .and_then(|v| v.checked_add(epsilon_bound))
            .and_then(|v| v.checked_add(target))
            .and_then(|v| v.checked_add(self.normalization_tolerance as u128))
            .ok_or("normalization capacity")?;
        if bound >= center {
            return Err("normalization capacity");
        }
        Ok(())
    }
}
fn range_guard(g: &mut Builder, x: Slot, bits: u8) -> Result<Slot, &'static str> {
    let offset = g.public_constant(Scalar::new(1u64 << (bits - 1)));
    let nonnegative = g.add_op(x, offset)?;
    g.floor_div_const(
        nonnegative,
        constant_floor::Config {
            shift: bits,
            numerator_min: 0,
            numerator_bits: bits,
            quotient_min: 0,
            quotient_bits: 1,
        },
    )
}
fn row(g: &mut Builder, cfg: Config) -> Result<(Slot, Slot), &'static str> {
    let t = g.native_terminal(cfg.token_bits as usize, false)?;
    let axes = (cfg.feature_bits as usize..(cfg.feature_bits + cfg.token_bits) as usize).collect();
    let broad = g.native_broadcast(t, (cfg.feature_bits + cfg.token_bits) as usize, axes)?;
    Ok((t, broad))
}
fn feature(g: &mut Builder, cfg: Config) -> Result<(Slot, Slot), &'static str> {
    let t = g.native_terminal(cfg.feature_bits as usize, true)?;
    let broad = g.native_broadcast(
        t,
        (cfg.feature_bits + cfg.token_bits) as usize,
        (0..cfg.feature_bits as usize).collect(),
    )?;
    Ok((t, broad))
}
pub fn build(cfg: Config) -> Result<FusedPlan, &'static str> {
    cfg.validate()?;
    let mut g = Builder::new();
    let (mean, ab) = row(&mut g, cfg)?;
    let (divisor, db) = row(&mut g, cfg)?;
    let (correction, hb) = row(&mut g, cfg)?;
    let mut guards = vec![range_guard(&mut g, ab, cfg.mean_bits)?];
    let eps = bounded_epsilon::append(&mut g, db, hb, cfg.epsilon)?;
    guards.extend(eps.guards);
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut gammas = Vec::new();
    let mut betas = Vec::new();
    let mut zs = Vec::new();
    let mut rs = Vec::new();
    let mut squares = None;
    let mut errors = Vec::new();
    for _ in 0..cfg.chunks {
        let x = g.terminal();
        let y = g.terminal();
        let (gamma, gb) = feature(&mut g, cfg)?;
        let (beta, bb) = feature(&mut g, cfg)?;
        inputs.push(x);
        outputs.push(y);
        gammas.push(gamma);
        betas.push(beta);
        guards.push(range_guard(&mut g, gb, cfg.weight_bits)?);
        guards.push(range_guard(&mut g, bb, cfg.weight_bits)?);
        guards.push(range_guard(&mut g, y, cfg.output_bits)?);
        let v = g.sub(x, ab)?;
        let z = g.wide_floor_div(v, db, cfg.division)?;
        let dz = g.mul(db, z)?;
        let rem = g.sub(v, dz)?;
        zs.push(z);
        rs.push(rem);
        let mut z2 = g.mul(z, z)?;
        for bit in 0..cfg.feature_bits {
            z2 = g.sum(z2, bit)?;
        }
        squares = Some(match squares {
            None => z2,
            Some(prev) => g.add_op(prev, z2)?,
        });
        let prod = g.mul(z, gb)?;
        let out = g.floor_div_const(prod, cfg.output_floor)?;
        let out = g.add_op(out, bb)?;
        let diff = g.sub(out, y)?;
        errors.push(g.mul(diff, diff)?);
    }
    guards.push(bounded_mean::append(
        &mut g,
        &zs,
        &rs,
        db,
        cfg.feature_bits,
    )?);
    let norm = g.add_op(squares.ok_or("chunks")?, eps.epsilon)?;
    let tolerance = g.public_constant(Scalar::new(cfg.normalization_tolerance));
    let norm = g.add_op(norm, tolerance)?;
    let target = (cfg.epsilon.features as u64)
        .checked_mul(1 << cfg.epsilon.output_fraction_bits)
        .ok_or("target")?;
    let target = g.public_constant(Scalar::new(target));
    let norm = g.sub(norm, target)?;
    let max = cfg
        .normalization_tolerance
        .checked_mul(2)
        .ok_or("tolerance")?;
    let bits = (64 - max.leading_zeros()) as u8;
    let divisor_u32 = u32::try_from(max + 1).map_err(|_| "tolerance")?;
    let norm_gate = g.floor_divisor(
        norm,
        constant_divisor::Config {
            divisor: divisor_u32,
            numerator_min: 0,
            numerator_bits: bits,
            quotient_min: 0,
            quotient_bits: 1,
        },
    )?;
    guards.push(norm_gate);
    let mut root = errors[0];
    for &e in &errors[1..] {
        root = g.add_op(root, e)?;
    }
    for guard in guards {
        root = g.add_op(root, guard)?;
    }
    let plan = g.finish(root, true)?;
    Ok(FusedPlan {
        config: cfg,
        plan,
        inputs,
        outputs,
        gammas,
        betas,
        mean,
        divisor,
        correction,
        root,
    })
}
