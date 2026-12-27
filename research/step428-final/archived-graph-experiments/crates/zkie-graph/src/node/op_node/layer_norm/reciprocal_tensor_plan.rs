//! Experimental instance-derived Tensor LayerNorm relation plans.
//! The enclosing OpNode must authenticate terminals, prove ranges, bind the
//! identity and transcript, and close all claims. These plans alone are not a proof.
use super::{
    reciprocal_affine,
    reciprocal_instance::Frozen,
    reciprocal_mean_compact,
    reciprocal_row_plan::{self, RowPlan},
    reciprocal_statistics, reciprocal_strategy, reciprocal_tensor_product,
};
use crate::{
    builder::Builder,
    plan::{execution::Slot, runtime::Plan},
};

pub struct FeatureInputs {
    pub normalized: Vec<Slot>,
    pub remainders: Vec<Vec<Slot>>,
    pub middle: Option<[Vec<Slot>; 2]>,
}
pub struct StatisticsPlan {
    pub virtualized: bool,
    pub plan: Plan,
    pub feature: FeatureInputs,
    pub statistics: Vec<Slot>,
    pub roots: Vec<Slot>,
}
pub struct MeanPlan {
    pub plan: Plan,
    pub feature: FeatureInputs,
    pub reciprocal: Slot,
    pub mean_remainder: Slot,
    pub rhs: Vec<Slot>,
    pub carries: Vec<Slot>,
    pub roots: Vec<Slot>,
}
pub struct ProductPlan {
    pub plan: Plan,
    pub feature: FeatureInputs,
    pub input: Vec<Slot>,
    pub mean: Slot,
    pub reciprocal: Slot,
    pub middle: Option<[Vec<Slot>; 2]>,
    pub roots: Vec<Slot>,
}
pub struct AffinePlan {
    pub plan: Plan,
    pub normalized: Vec<Slot>,
    pub gamma: Vec<Slot>,
    pub beta: Vec<Slot>,
    pub output: Vec<Slot>,
}
pub struct TensorPlan {
    pub row: RowPlan,
    pub statistics: StatisticsPlan,
    pub mean: MeanPlan,
    pub product: ProductPlan,
    pub affine: AffinePlan,
    pub token_bits: u8,
    pub feature_bits: u8,
}
fn feature_inputs(
    g: &mut Builder,
    chunks: usize,
    limbs: usize,
    instance: &Frozen,
    produces_normalized: bool,
) -> Result<FeatureInputs, &'static str> {
    let normalized = if produces_normalized {
        Vec::new()
    } else {
        (0..chunks).map(|_| g.deferred_terminal()).collect()
    };
    let middle = match instance.strategy() {
        reciprocal_strategy::Strategy::Direct(_) => None,
        reciprocal_strategy::Strategy::Split(_) => Some([
            (0..chunks)
                .map(|_| g.deferred_terminal())
                .collect::<Vec<_>>(),
            (0..chunks)
                .map(|_| g.deferred_terminal())
                .collect::<Vec<_>>(),
        ]),
    };
    let mut remainders = Vec::with_capacity(limbs);
    for limb in 0..limbs {
        if produces_normalized {
            remainders.push(Vec::new());
            continue;
        }
        if limb == 1 {
            if let (Some(parts), reciprocal_strategy::Strategy::Split(cfg)) =
                (&middle, instance.strategy())
            {
                let shift = cfg
                    .split_bits
                    .checked_sub(instance.config().limb_bits)
                    .ok_or("reciprocal middle split")?;
                let factor = 1u64
                    .checked_shl(u32::from(shift))
                    .ok_or("reciprocal middle factor")?;
                remainders.push(
                    (0..chunks)
                        .map(|k| g.weighted_add(parts[0][k], parts[1][k], factor))
                        .collect::<Result<Vec<_>, _>>()?,
                );
                continue;
            }
        }
        remainders.push((0..chunks).map(|_| g.deferred_terminal()).collect());
    }
    Ok(FeatureInputs {
        normalized,
        remainders,
        middle,
    })
}
fn broadcast(
    g: &mut Builder,
    s: Slot,
    total: u8,
    axes: std::ops::Range<u8>,
) -> Result<Slot, &'static str> {
    g.native_broadcast(s, usize::from(total), axes.map(usize::from).collect())
}
fn signed_width(min: i64, max: i64) -> Result<u8, &'static str> {
    if min >= 0 || max < 0 || i128::from(min) + i128::from(max) != -1 {
        return Err("tensor affine signed range");
    }
    let width = (128 - (i128::from(max) - i128::from(min)).leading_zeros()) as u8;
    if width == 0 || width > 30 || min != -(1i64 << (width - 1)) || max != (1i64 << (width - 1)) - 1
    {
        return Err("tensor affine signed width");
    }
    Ok(width)
}
/// Fixed shape is compiled once. Feature padding is deliberately unsupported.
pub fn build(
    instance: &Frozen,
    token_bits: u8,
    feature_bits: u8,
) -> Result<TensorPlan, &'static str> {
    let c = instance.config();
    let p = instance.profile()?;
    if token_bits == 0
        || token_bits > 9
        || feature_bits == 0
        || feature_bits > 10
        || token_bits + feature_bits > 20
        || c.features % (1usize << feature_bits) != 0
    {
        return Err("reciprocal tensor shape");
    }
    let chunks = c.features / (1usize << feature_bits);
    if chunks == 0 || chunks > 16 {
        return Err("reciprocal tensor chunks");
    }
    let total = token_bits + feature_bits;
    let r = p.remainder_limbs;
    let stcfg = reciprocal_statistics::Config {
        chunks,
        feature_bits,
        quotient_bits: c.normalized_total_bits,
        limb_bits: c.limb_bits,
        limbs: r,
    };
    let virtual_statistics =
        usize::from(token_bits) >= zkie_core::pcs::whir::Backend::minimum_num_variables();
    let row = reciprocal_row_plan::build_with_virtual_statistics(instance, virtual_statistics)?;
    let mut g = Builder::new();
    let feature = feature_inputs(&mut g, chunks, r, instance, false)?;
    let statistics: Vec<_> = if virtual_statistics {
        Vec::new()
    } else {
        (0..row.statistics.len())
            .map(|_| g.native_terminal(usize::from(token_bits), false))
            .collect::<Result<_, _>>()?
    };
    let stats = reciprocal_statistics::append_squares(
        &mut g,
        stcfg,
        &feature.normalized,
        &feature.remainders,
    )?;
    if stats.len() != row.statistics.len() {
        return Err("reciprocal tensor statistics");
    }
    let (statistics, roots) = if virtual_statistics {
        (stats.clone(), stats)
    } else {
        if stats.len() != statistics.len() {
            return Err("reciprocal tensor statistics");
        }
        let mut roots = Vec::new();
        for (&a, &b) in stats.iter().zip(&statistics) {
            let b = broadcast(&mut g, b, total, feature_bits..total)?;
            roots.push(g.sub(a, b)?);
        }
        (statistics, roots)
    };
    let plan = g
        .finish_multi(roots.clone(), true)?
        .with_terminal_claim_merging()?;
    let statistics = StatisticsPlan {
        virtualized: virtual_statistics,
        plan,
        feature,
        statistics,
        roots,
    };
    let mut g = Builder::new();
    let feature = feature_inputs(&mut g, chunks, r, instance, false)?;
    let reciprocal = g.native_terminal(usize::from(token_bits), false)?;
    let mean_remainder = g.native_terminal(usize::from(token_bits), false)?;
    let mean_bits = (usize::BITS - (c.features - 1).leading_zeros()) as usize;
    let cols = (usize::from(p.reciprocal_bits) + mean_bits)
        .div_ceil(usize::from(c.limb_bits))
        .max(r)
        .max(usize::from(p.product_shift) / usize::from(c.limb_bits) + 1);
    let rhs: Vec<_> = (0..cols)
        .map(|_| g.native_terminal(usize::from(token_bits), false))
        .collect::<Result<_, _>>()?;
    let carries: Vec<_> = (0..cols.saturating_sub(1))
        .map(|_| g.native_terminal(usize::from(token_bits), false))
        .collect::<Result<_, _>>()?;
    let br = broadcast(&mut g, reciprocal, total, feature_bits..total)?;
    let ra = broadcast(&mut g, mean_remainder, total, feature_bits..total)?;
    let rr: Vec<_> = rhs
        .iter()
        .map(|&s| broadcast(&mut g, s, total, feature_bits..total))
        .collect::<Result<_, _>>()?;
    let cc: Vec<_> = carries
        .iter()
        .map(|&s| broadcast(&mut g, s, total, feature_bits..total))
        .collect::<Result<_, _>>()?;
    let sums = reciprocal_statistics::append_means(
        &mut g,
        stcfg,
        &feature.normalized,
        &feature.remainders,
    )?;
    let roots = reciprocal_mean_compact::append(
        &mut g,
        reciprocal_mean_compact::Config {
            features: c.features,
            limb_bits: c.limb_bits,
            quotient_bits: c.normalized_total_bits,
            reciprocal_bits: p.reciprocal_bits,
            carry_bits: 30,
            shift: p.product_shift,
        },
        &reciprocal_mean_compact::Inputs {
            quotient_sum: sums.quotient_sum,
            remainder_sums: &sums.remainder_sums,
            reciprocal: br,
            mean_remainder: ra,
            rhs: &rr,
            carries: &cc,
        },
    )?;
    let plan = g
        .finish_multi(roots.clone(), true)?
        .with_terminal_claim_merging()?;
    let mean = MeanPlan {
        plan,
        feature,
        reciprocal,
        mean_remainder,
        rhs,
        carries,
        roots,
    };
    let mut g = Builder::new();
    let mut feature = feature_inputs(&mut g, chunks, r, instance, true)?;
    let input = (0..chunks)
        .map(|_| g.deferred_terminal())
        .collect::<Vec<_>>();
    let mean_slot = g.native_terminal(usize::from(token_bits), false)?;
    let reciprocal = g.native_terminal(usize::from(token_bits), false)?;
    let a = broadcast(&mut g, mean_slot, total, feature_bits..total)?;
    let b = broadcast(&mut g, reciprocal, total, feature_bits..total)?;
    let middle = feature.middle.clone();
    let mut roots = Vec::new();
    for k in 0..chunks {
        let centered = g.sub(input[k], a)?;
        let (normalized, rem, relations) = reciprocal_tensor_product::append_outputs_configured(
            &mut g,
            instance.strategy(),
            c.limb_bits,
            centered,
            b,
            middle.as_ref().map(|m| [m[0][k], m[1][k]]),
        )?;
        if rem.len() != r {
            return Err("reciprocal remainder producer shape");
        }
        feature.normalized.push(normalized);
        for (slots, output) in feature.remainders.iter_mut().zip(rem) {
            if let Some(output) = output {
                slots.push(output);
            }
        }
        roots.extend(relations);
    }
    let mut product_roots = roots.clone();
    product_roots.extend_from_slice(&feature.normalized);
    for (r, outputs) in feature.remainders.iter().enumerate() {
        if r == 1 && feature.middle.is_some() {
            continue;
        }
        product_roots.extend_from_slice(outputs);
    }
    let plan = g
        .finish_multi(product_roots, true)?
        .with_terminal_claim_merging()?;
    let product = ProductPlan {
        plan,
        feature,
        input,
        mean: mean_slot,
        reciprocal,
        middle,
        roots,
    };
    let mut g = Builder::new();
    let normalized = (0..chunks)
        .map(|_| g.deferred_terminal())
        .collect::<Vec<_>>();
    let gamma: Vec<_> = (0..chunks)
        .map(|_| g.native_terminal(usize::from(feature_bits), true))
        .collect::<Result<_, _>>()?;
    let beta: Vec<_> = (0..chunks)
        .map(|_| g.native_terminal(usize::from(feature_bits), true))
        .collect::<Result<_, _>>()?;
    let acfg = reciprocal_affine::Config {
        normalized_fraction_bits: c.normalized_fraction_bits,
        normalized_bits: c.normalized_total_bits,
        gamma_fraction_bits: c.ports.gamma.fraction_bits,
        gamma_bits: signed_width(c.ports.gamma.min, c.ports.gamma.max)?,
        beta_fraction_bits: c.ports.beta.fraction_bits,
        beta_bits: signed_width(c.ports.beta.min, c.ports.beta.max)?,
        output_fraction_bits: c.ports.y.fraction_bits,
    };
    let mut output = Vec::new();
    for k in 0..chunks {
        let gg = broadcast(&mut g, gamma[k], total, 0..feature_bits)?;
        let bb = broadcast(&mut g, beta[k], total, 0..feature_bits)?;
        output.push(reciprocal_affine::append(
            &mut g,
            acfg,
            normalized[k],
            gg,
            bb,
        )?);
    }
    let plan = g
        .finish_multi(output.clone(), true)?
        .with_terminal_claim_merging()?;
    let affine = AffinePlan {
        plan,
        normalized,
        gamma,
        beta,
        output,
    };
    Ok(TensorPlan {
        row,
        statistics,
        mean,
        product,
        affine,
        token_bits,
        feature_bits,
    })
}
impl TensorPlan {
    /// This identity must be included in the enclosing model ProofDAGId.
    pub fn frozen_identity(&self, instance: &Frozen) -> Result<[u8; 32], &'static str> {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(b"reciprocal-tensor-plan-v9");
        h.update([self.token_bits, self.feature_bits]);
        if usize::from(self.token_bits) < zkie_core::pcs::whir::Backend::minimum_num_variables() {
            h.update(b"constrained-zero-row-pcs-padding-v1");
        }
        h.update(self.row.frozen_identity(instance)?);
        let sources = super::reciprocal_tensor_sources::Layout::new(self)?.canonical();
        h.update((sources.len() as u64).to_le_bytes());
        h.update(sources);
        for plan in [
            &self.statistics.plan,
            &self.mean.plan,
            &self.product.plan,
            &self.affine.plan,
        ] {
            for bytes in [plan.topology_bytes()?, plan.relation_versions()?] {
                h.update((bytes.len() as u64).to_le_bytes());
                h.update(bytes);
            }
        }
        Ok(h.finalize().into())
    }
}
