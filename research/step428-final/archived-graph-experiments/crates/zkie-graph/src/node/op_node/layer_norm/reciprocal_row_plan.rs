//! Shape-derived row constraint plan for experimental reciprocal LayerNorm.
//! It does not close source Claims or range proofs; caller must do both.
use super::{
    reciprocal_adjacent, reciprocal_bound, reciprocal_instance::Frozen, reciprocal_square_compact,
    reciprocal_square_link, reciprocal_variance,
};
use crate::{
    builder::Builder,
    plan::{execution::Slot, runtime::Plan},
};

#[derive(Clone, Copy, Debug)]
pub enum Range {
    Unsigned(u8),
    Signed(u8),
    ImpliedByDigits,
}
#[derive(Clone, Copy, Debug)]
pub struct Terminal {
    pub slot: Slot,
    pub range: Range,
}
pub struct RowPlan {
    pub plan: Plan,
    pub terminals: Vec<Terminal>,
    pub roots: Vec<Slot>,
    pub reciprocal: Slot,
    pub reciprocal_digits: Vec<Slot>,
    pub mean_remainder: Slot,
    pub squared_deviations: Vec<Slot>,
    pub statistics: Vec<Slot>,
}
impl RowPlan {
    /// Identity of this row plan and its externally checked terminal ranges.
    /// The enclosing ProofDAG must bind this value to the request/model.
    pub fn frozen_identity(&self, instance: &Frozen) -> Result<[u8; 32], &'static str> {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(b"reciprocal-row-plan-v1");
        for bytes in [
            instance.canonical_spec(),
            self.plan.topology_bytes()?,
            self.plan.relation_versions()?,
        ] {
            h.update((bytes.len() as u64).to_le_bytes());
            h.update(bytes);
        }
        h.update((self.terminals.len() as u64).to_le_bytes());
        for t in &self.terminals {
            match t.range {
                Range::Unsigned(bits) => h.update([0, bits]),
                Range::Signed(bits) => h.update([1, bits]),
                Range::ImpliedByDigits => h.update([2, 0]),
            }
        }
        Ok(h.finalize().into())
    }
}
/// Build from a frozen instance. This is one part of the tensor relation;
/// caller supplies row witness sources and proves every terminal range.
pub fn build(instance: &Frozen) -> Result<RowPlan, &'static str> {
    build_with_virtual_statistics(instance, false)
}
/// When the enclosing tensor has an unpadded native row domain, return row
/// statistic claims to its producer instead of committing those statistics.
pub fn build_with_virtual_statistics(
    instance: &Frozen,
    virtual_statistics: bool,
) -> Result<RowPlan, &'static str> {
    let c = instance.config();
    let p = instance.profile()?;
    let w = c.limb_bits;
    let b = p.reciprocal_limbs;
    let sq = 2 * b;
    let v = p.variance_limbs;
    let product = sq + v;
    let sl = p.squared_deviation_limbs;
    let out = p.row_square_limbs;
    let r = p.remainder_limbs;
    if b == 0
        || b > 16
        || sl == 0
        || sl > 16
        || v == 0
        || v > 16
        || product > 32
        || out == 0
        || out > 16
        || r == 0
        || r > 4
    {
        return Err("reciprocal row profile");
    }
    let terms = sq.min(v).max(sq.min(sl)).max(b);
    let extra = usize::BITS - (terms.saturating_sub(1)).leading_zeros();
    let carry_bits = u32::from(w) + extra + 1;
    if carry_bits > 30 {
        return Err("reciprocal product carry width");
    }
    let carry_bits = carry_bits as u8;
    let variance_carry = 30u8;
    let mean_bits = (usize::BITS - (c.features - 1).leading_zeros()) as u8;
    if mean_bits == 0 || mean_bits > 30 {
        return Err("reciprocal row feature width");
    }
    let mut g = Builder::new();
    let mut terminals = Vec::new();
    let mut take = |count: usize, range: Range| -> Vec<Slot> {
        (0..count)
            .map(|_| {
                let slot = if virtual_statistics && matches!(range, Range::ImpliedByDigits) {
                    g.deferred_terminal()
                } else {
                    g.terminal()
                };
                terminals.push(Terminal { slot, range });
                slot
            })
            .collect()
    };
    let reciprocal = take(1, Range::Unsigned(p.reciprocal_bits))[0];
    let successor = take(b, Range::Unsigned(w));
    let variance = take(v, Range::Unsigned(w));
    let square = take(sq, Range::Unsigned(w));
    let successor_square = take(sq, Range::Unsigned(w));
    let lower = take(product, Range::Unsigned(w));
    let upper = take(product, Range::Unsigned(w));
    let square_carry = take(sq - 1, Range::Unsigned(carry_bits));
    let successor_square_carry = take(sq - 1, Range::Unsigned(carry_bits));
    let lower_carry = take(product - 1, Range::Unsigned(carry_bits));
    let upper_carry = take(product - 1, Range::Unsigned(carry_bits));
    let lower_gap = take(product, Range::Unsigned(w));
    let upper_gap = take(product, Range::Unsigned(w));
    let lower_borrow = take(product - 1, Range::Unsigned(1));
    let upper_borrow = take(product - 1, Range::Unsigned(1));
    let increment = take(b - 1, Range::Unsigned(1));
    let predecessor = take(b, Range::Unsigned(w));
    let predecessor_carry = take(b - 1, Range::Unsigned(1));
    let squared_deviations = take(sl, Range::Unsigned(w));
    let ra = take(1, Range::Unsigned(mean_bits))[0];
    let variance_carries = take(v - 1, Range::Signed(variance_carry));
    let ra_guard = take(1, Range::Unsigned(mean_bits))[0];
    let n = 1 + r + r * (r + 1) / 2;
    let statistics = take(n, Range::ImpliedByDigits);
    let raw_digits = take(3 * n, Range::Signed(w + 1));
    let digits: Vec<[Slot; 3]> = raw_digits
        .chunks_exact(3)
        .map(|v| [v[0], v[1], v[2]])
        .collect();
    let output = take(out, Range::Unsigned(w));
    let row_carries = take(out - 1, Range::Signed(30));
    let square_carries = take(sq + sl - 1, Range::Unsigned(carry_bits));
    drop(take);
    // Decompose one native B DataNode through proven constant-floor relations.
    // The limbs are virtual graph values, not independent terminal commitments.
    let mut rec = Vec::with_capacity(b);
    let mut current = reciprocal;
    let mut remaining = p.reciprocal_bits;
    let radix = if b > 1 {
        Some(g.public_constant(zkie_core::pcs::whir::Scalar::new(1u64 << w)))
    } else {
        None
    };
    for _ in 0..b - 1 {
        let quotient_bits = remaining
            .checked_sub(w)
            .filter(|&v| v > 0)
            .ok_or("reciprocal digit width")?;
        let cfg = zkie_core::protocols::division::constant_floor::Config {
            shift: w,
            numerator_min: 0,
            numerator_bits: remaining,
            quotient_min: 0,
            quotient_bits,
        };
        let high = g.floor_div_const(current, cfg)?;
        let scaled = g.mul(high, radix.ok_or("reciprocal radix")?)?;
        let low = g.sub(current, scaled)?;
        rec.push(low);
        current = high;
        remaining = quotient_bits;
    }
    rec.push(current);
    let variance_config = reciprocal_variance::Config {
        features: u32::try_from(c.features).map_err(|_| "features")?,
        input_fraction_bits: c.ports.x.fraction_bits,
        epsilon_numerator: u32::try_from(c.epsilon_numerator).map_err(|_| "epsilon")?,
        epsilon_denominator: u32::try_from(c.epsilon_denominator).map_err(|_| "epsilon")?,
        limb_bits: w,
        carry_bits: variance_carry,
    };
    let variance_inputs = reciprocal_variance::Inputs {
        squared_deviations: &squared_deviations,
        mean_remainder: ra,
        mean_remainder_guard: ra_guard,
        variance: &variance,
        carries: &variance_carries,
    };
    let target = reciprocal_bound::target(variance_config, c.ports.b.fraction_bits, product)?;
    let bound_config = reciprocal_adjacent::Config {
        limb_bits: w,
        carry_bits,
        target,
    };
    let bound = reciprocal_adjacent::Inputs {
        reciprocal: &rec,
        successor: &successor,
        predecessor: &predecessor,
        predecessor_carry: &predecessor_carry,
        variance: &variance,
        square: &square,
        successor_square: &successor_square,
        lower_product: &lower,
        upper_product: &upper,
        square_carry: &square_carry,
        successor_square_carry: &successor_square_carry,
        lower_carry: &lower_carry,
        upper_carry: &upper_carry,
        lower_gap: &lower_gap,
        upper_gap: &upper_gap,
        lower_borrow: &lower_borrow,
        upper_borrow: &upper_borrow,
        increment_carry: &increment,
    };
    let mut roots = reciprocal_bound::append(
        &mut g,
        variance_config,
        &variance_inputs,
        c.ports.b.fraction_bits,
        &bound_config,
        &bound,
    )?;
    let row = reciprocal_square_compact::Inputs {
        statistics: &statistics,
        digits: &digits,
        output: &output,
        carries: &row_carries,
    };
    roots.extend(reciprocal_square_compact::append(
        &mut g,
        p.product_shift,
        w,
        &row,
    )?);
    roots.extend(reciprocal_square_link::append(
        &mut g,
        w,
        carry_bits,
        &square,
        &squared_deviations,
        &output,
        &square_carries,
    )?);
    let plan = g
        .finish_multi(roots.clone(), true)?
        .with_terminal_claim_merging()?;
    Ok(RowPlan {
        plan,
        terminals,
        roots,
        reciprocal,
        reciprocal_digits: rec,
        mean_remainder: ra,
        squared_deviations,
        statistics,
    })
}
