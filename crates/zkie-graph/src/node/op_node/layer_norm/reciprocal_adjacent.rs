//! Adjacent-square limb relations for a reciprocal LayerNorm instance.
//!
//! These relations alone do not prove LayerNorm. The caller must connect the
//! reciprocal and variance digits to their producers, prove positivity and
//! every digit, carry and borrow range, and close each returned zero Claim.
use crate::{
    builder::Builder,
    node::op_node::limb_carry::{self, ProductConfig},
    plan::execution::Slot,
};
use zkie_core::pcs::whir::Scalar;

/// All arrays use little-endian limbs. Adjacent arrays must reference the
/// same DataNodes at every use, not independently committed copies.
pub struct Inputs<'a> {
    pub reciprocal: &'a [Slot],
    pub successor: &'a [Slot],
    /// Reciprocal minus one, used to enforce strict positivity.
    pub predecessor: &'a [Slot],
    pub predecessor_carry: &'a [Slot],
    pub variance: &'a [Slot],
    pub square: &'a [Slot],
    pub successor_square: &'a [Slot],
    pub lower_product: &'a [Slot],
    pub upper_product: &'a [Slot],
    pub square_carry: &'a [Slot],
    pub successor_square_carry: &'a [Slot],
    pub lower_carry: &'a [Slot],
    pub upper_carry: &'a [Slot],
    pub lower_gap: &'a [Slot],
    pub upper_gap: &'a [Slot],
    pub lower_borrow: &'a [Slot],
    pub upper_borrow: &'a [Slot],
    pub increment_carry: &'a [Slot],
}

#[derive(Clone, Debug)]
pub struct Config {
    pub limb_bits: u8,
    pub carry_bits: u8,
    /// Public target J in little-endian limbs; J+1 must fit this width.
    pub target: Vec<u64>,
}

fn product(
    g: &mut Builder,
    bits: u8,
    cbits: u8,
    a: &[Slot],
    b: &[Slot],
    out: &[Slot],
    carries: &[Slot],
    zero: Slot,
    roots: &mut Vec<Slot>,
) -> Result<(), &'static str> {
    let n = a
        .len()
        .checked_add(b.len())
        .ok_or("reciprocal product shape")?;
    if a.is_empty() || b.is_empty() || out.len() != n || carries.len() + 1 != n {
        return Err("reciprocal product shape");
    }
    for column in 0..n {
        let mut left = Vec::new();
        let mut right = Vec::new();
        for (i, &v) in a.iter().enumerate() {
            if column >= i && column - i < b.len() {
                left.push(v);
                right.push(b[column - i]);
            }
        }
        if left.is_empty() {
            left.push(zero);
            right.push(zero);
        }
        let ci = if column == 0 {
            zero
        } else {
            carries[column - 1]
        };
        let co = if column + 1 == n {
            zero
        } else {
            carries[column]
        };
        roots.push(limb_carry::append_product(
            g,
            ProductConfig {
                limb_bits: bits,
                carry_bits: cbits,
                terms: left.len(),
            },
            &left,
            &right,
            out[column],
            ci,
            co,
        )?);
    }
    Ok(())
}

/// Builds B+1 and the two exact multi-limb inequalities B²I <= J < (B+1)²I.
/// The returned roots must each be proved zero at verifier-derived points.
pub fn append(g: &mut Builder, cfg: &Config, i: &Inputs<'_>) -> Result<Vec<Slot>, &'static str> {
    if cfg.limb_bits == 0
        || cfg.limb_bits > 20
        || cfg.carry_bits < 2
        || cfg.carry_bits > 30
        || i.reciprocal.is_empty()
        || i.reciprocal.len() != i.successor.len()
        || i.increment_carry.len() + 1 != i.reciprocal.len()
        || i.predecessor.len() != i.reciprocal.len()
        || i.predecessor_carry.len() + 1 != i.reciprocal.len()
    {
        return Err("reciprocal adjacent configuration");
    }
    let base = 1u64 << cfg.limb_bits;
    let n = i
        .reciprocal
        .len()
        .checked_mul(2)
        .and_then(|n| n.checked_add(i.variance.len()))
        .ok_or("reciprocal target shape")?;
    if i.variance.is_empty()
        || cfg.target.len() != n
        || cfg.target.iter().any(|&x| x >= base)
        || i.lower_gap.len() != n
        || i.upper_gap.len() != n
        || i.lower_borrow.len() + 1 != n
        || i.upper_borrow.len() + 1 != n
    {
        return Err("reciprocal target shape");
    }
    let mut successor = cfg.target.clone();
    let mut carry = 1u64;
    for digit in &mut successor {
        let x = *digit + carry;
        *digit = x % base;
        carry = x / base;
    }
    if carry != 0 {
        return Err("reciprocal target overflow");
    }
    let zero = g.public_constant(Scalar::new(0));
    let one = g.public_constant(Scalar::new(1));
    let radix = g.public_constant(Scalar::new(base));
    let mut roots = Vec::new();
    for column in 0..i.reciprocal.len() {
        let ci = if column == 0 {
            one
        } else {
            i.increment_carry[column - 1]
        };
        let co = if column + 1 == i.reciprocal.len() {
            zero
        } else {
            i.increment_carry[column]
        };
        let left = g.add_op(i.reciprocal[column], ci)?;
        let factor = g.mul(co, radix)?;
        let right = g.add_op(i.successor[column], factor)?;
        roots.push(g.sub(left, right)?);
    }
    // Range-checked predecessor plus one equals B, so B is strictly positive.
    for column in 0..i.predecessor.len() {
        let ci = if column == 0 {
            one
        } else {
            i.predecessor_carry[column - 1]
        };
        let co = if column + 1 == i.predecessor.len() {
            zero
        } else {
            i.predecessor_carry[column]
        };
        let left = g.add_op(i.predecessor[column], ci)?;
        let factor = g.mul(co, radix)?;
        let right = g.add_op(i.reciprocal[column], factor)?;
        roots.push(g.sub(left, right)?);
    }
    product(
        g,
        cfg.limb_bits,
        cfg.carry_bits,
        i.reciprocal,
        i.reciprocal,
        i.square,
        i.square_carry,
        zero,
        &mut roots,
    )?;
    product(
        g,
        cfg.limb_bits,
        cfg.carry_bits,
        i.successor,
        i.successor,
        i.successor_square,
        i.successor_square_carry,
        zero,
        &mut roots,
    )?;
    product(
        g,
        cfg.limb_bits,
        cfg.carry_bits,
        i.square,
        i.variance,
        i.lower_product,
        i.lower_carry,
        zero,
        &mut roots,
    )?;
    product(
        g,
        cfg.limb_bits,
        cfg.carry_bits,
        i.successor_square,
        i.variance,
        i.upper_product,
        i.upper_carry,
        zero,
        &mut roots,
    )?;
    for col in 0..n {
        let j = g.public_constant(Scalar::new(cfg.target[col]));
        let jp = g.public_constant(Scalar::new(successor[col]));
        let li = if col == 0 {
            zero
        } else {
            i.lower_borrow[col - 1]
        };
        let lo = if col + 1 == n {
            zero
        } else {
            i.lower_borrow[col]
        };
        let ui = if col == 0 {
            zero
        } else {
            i.upper_borrow[col - 1]
        };
        let uo = if col + 1 == n {
            zero
        } else {
            i.upper_borrow[col]
        };
        roots.push(limb_carry::append_difference(
            g,
            cfg.limb_bits,
            j,
            i.lower_product[col],
            i.lower_gap[col],
            li,
            lo,
        )?);
        roots.push(limb_carry::append_difference(
            g,
            cfg.limb_bits,
            i.upper_product[col],
            jp,
            i.upper_gap[col],
            ui,
            uo,
        )?);
    }
    Ok(roots)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_shapes_and_target_overflow_are_checked() {
        let mut g = Builder::new();
        let s: Vec<_> = (0..122).map(|_| g.terminal()).collect();
        let inputs = Inputs {
            reciprocal: &s[0..2],
            successor: &s[2..4],
            predecessor: &s[119..121],
            predecessor_carry: &s[121..122],
            variance: &s[4..12],
            square: &s[12..16],
            successor_square: &s[16..20],
            lower_product: &s[20..32],
            upper_product: &s[32..44],
            square_carry: &s[44..47],
            successor_square_carry: &s[47..50],
            lower_carry: &s[50..61],
            upper_carry: &s[61..72],
            lower_gap: &s[72..84],
            upper_gap: &s[84..96],
            lower_borrow: &s[96..107],
            upper_borrow: &s[107..118],
            increment_carry: &s[118..119],
        };
        let mut cfg = Config {
            limb_bits: 20,
            carry_bits: 23,
            target: vec![0; 12],
        };
        assert_eq!(append(&mut g, &cfg, &inputs).unwrap().len(), 60);
        cfg.target.pop();
        assert!(append(&mut g, &cfg, &inputs).is_err());
        cfg.target = vec![(1 << 20) - 1; 12];
        assert!(append(&mut g, &cfg, &inputs).is_err());
        cfg.limb_bits = 21;
        assert!(append(&mut g, &cfg, &inputs).is_err());
    }
}
