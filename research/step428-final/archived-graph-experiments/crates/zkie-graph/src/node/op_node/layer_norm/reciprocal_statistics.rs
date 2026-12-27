//! Experimental row aggregates for reciprocal LayerNorm.
//! Input bounds and source Claim routing are caller obligations. These
//! aggregate relations by themselves do not prove variance or normalization.
use crate::{builder::Builder, plan::execution::Slot};

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub chunks: usize,
    pub feature_bits: u8,
    pub quotient_bits: u8,
    pub limb_bits: u8,
    pub limbs: usize,
}
impl Config {
    pub fn validate(self) -> Result<(), &'static str> {
        if self.chunks == 0
            || self.chunks > 16
            || self.feature_bits == 0
            || self.feature_bits > 16
            || self.quotient_bits < 2
            || self.quotient_bits > 30
            || self.limb_bits == 0
            || self.limb_bits > 20
            || self.limbs == 0
            || self.limbs > 4
        {
            return Err("reciprocal statistics configuration");
        }
        let n = (self.chunks as u128) << self.feature_bits;
        let z = 1u128 << (self.quotient_bits - 1);
        let r = (1u128 << self.limb_bits) - 1;
        let center = ((1u128 << 64) - (1u128 << 32)) / 2;
        if n * z * z >= center || n * z * r >= center || n * r * r >= center {
            return Err("reciprocal statistics capacity");
        }
        Ok(())
    }
}
pub struct Statistics {
    pub quotient_sum: Slot,
    pub quotient_square_sum: Slot,
    pub remainder_sums: Vec<Slot>,
    pub quotient_remainder_sums: Vec<Slot>,
    pub remainder_product_sums: Vec<Vec<Slot>>,
}
fn reduce(g: &mut Builder, values: &[Slot], feature_bits: u8) -> Result<Slot, &'static str> {
    let mut result = None;
    for &value in values {
        let mut row = value;
        for bit in 0..feature_bits {
            row = g.sum(row, bit)?;
        }
        result = Some(match result {
            None => row,
            Some(prev) => g.add_op(prev, row)?,
        });
    }
    result.ok_or("reciprocal statistics shape")
}
/// The sums needed by the mean relation without generating square/cross terms.
pub struct MeanStatistics {
    pub quotient_sum: Slot,
    pub remainder_sums: Vec<Slot>,
}
pub fn append_means(
    g: &mut Builder,
    cfg: Config,
    z: &[Slot],
    limbs: &[Vec<Slot>],
) -> Result<MeanStatistics, &'static str> {
    cfg.validate()?;
    if z.len() != cfg.chunks
        || limbs.len() != cfg.limbs
        || limbs.iter().any(|v| v.len() != cfg.chunks)
    {
        return Err("reciprocal statistics shape");
    }
    let quotient_sum = reduce(g, z, cfg.feature_bits)?;
    let remainder_sums = limbs
        .iter()
        .map(|v| reduce(g, v, cfg.feature_bits))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(MeanStatistics {
        quotient_sum,
        remainder_sums,
    })
}
/// Square statistics in the order required by reciprocal_square_compact. The
/// caller connects the resulting Claims to row-level constraints.
pub fn append_squares(
    g: &mut Builder,
    cfg: Config,
    z: &[Slot],
    limbs: &[Vec<Slot>],
) -> Result<Vec<Slot>, &'static str> {
    cfg.validate()?;
    if z.len() != cfg.chunks
        || limbs.len() != cfg.limbs
        || limbs.iter().any(|v| v.len() != cfg.chunks)
    {
        return Err("reciprocal square statistics shape");
    }
    let mut products = Vec::new();
    for &v in z {
        products.push(g.mul(v, v)?);
    }
    let mut out = vec![reduce(g, &products, cfg.feature_bits)?];
    for limb in limbs {
        let mut products = Vec::new();
        for chunk in 0..cfg.chunks {
            products.push(g.mul(z[chunk], limb[chunk])?);
        }
        out.push(reduce(g, &products, cfg.feature_bits)?);
    }
    for left in 0..cfg.limbs {
        for right in left..cfg.limbs {
            let mut products = Vec::new();
            for chunk in 0..cfg.chunks {
                products.push(g.mul(limbs[left][chunk], limbs[right][chunk])?);
            }
            out.push(reduce(g, &products, cfg.feature_bits)?);
        }
    }
    Ok(out)
}
/// Each limb contains one input Slot per feature chunk. Caller authenticates
/// those slots against the original range bit witness and proves their ranges.
pub fn append(
    g: &mut Builder,
    cfg: Config,
    z: &[Slot],
    limbs: &[Vec<Slot>],
) -> Result<Statistics, &'static str> {
    cfg.validate()?;
    if z.len() != cfg.chunks
        || limbs.len() != cfg.limbs
        || limbs.iter().any(|v| v.len() != cfg.chunks)
    {
        return Err("reciprocal statistics shape");
    }
    let quotient_sum = reduce(g, z, cfg.feature_bits)?;
    let mut squares = Vec::new();
    for &x in z {
        squares.push(g.mul(x, x)?);
    }
    let quotient_square_sum = reduce(g, &squares, cfg.feature_bits)?;
    let mut remainder_sums = Vec::new();
    let mut quotient_remainder_sums = Vec::new();
    let mut remainder_product_sums: Vec<Vec<Slot>> = Vec::new();
    for a in 0..cfg.limbs {
        remainder_sums.push(reduce(g, &limbs[a], cfg.feature_bits)?);
        let mut products = Vec::new();
        for c in 0..cfg.chunks {
            products.push(g.mul(z[c], limbs[a][c])?);
        }
        quotient_remainder_sums.push(reduce(g, &products, cfg.feature_bits)?);
        let mut row = Vec::new();
        for b in 0..cfg.limbs {
            if b < a {
                row.push(remainder_product_sums[b][a]);
                continue;
            }
            let mut products = Vec::new();
            for c in 0..cfg.chunks {
                products.push(g.mul(limbs[a][c], limbs[b][c])?);
            }
            row.push(reduce(g, &products, cfg.feature_bits)?);
        }
        remainder_product_sums.push(row);
    }
    Ok(Statistics {
        quotient_sum,
        quotient_square_sum,
        remainder_sums,
        quotient_remainder_sums,
        remainder_product_sums,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validates_capacity() {
        let cfg = Config {
            chunks: 3,
            feature_bits: 8,
            quotient_bits: 18,
            limb_bits: 20,
            limbs: 3,
        };
        assert!(cfg.validate().is_ok());
        assert!(Config {
            chunks: 16,
            feature_bits: 16,
            quotient_bits: 30,
            ..cfg
        }
        .validate()
        .is_err());
    }
}
