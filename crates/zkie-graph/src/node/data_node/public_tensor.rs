//! Verifier-owned deterministic tensor rules and direct MLE evaluation.
use zkie_core::pcs::whir::Scalar;

/// Padded [head, query, key] causal mask in key-major LSB-first layout.
#[derive(Clone, Copy)]
pub struct CausalMask {
    heads: usize,
    tokens: usize,
    length: usize,
    lanes: usize,
}
impl CausalMask {
    pub fn new(heads: usize, tokens: usize, length: usize) -> Result<Self, &'static str> {
        if heads == 0 || !tokens.is_power_of_two() || length == 0 || length > tokens {
            return Err("causal mask shape");
        }
        let lanes = heads
            .checked_next_power_of_two()
            .and_then(|h| h.checked_mul(tokens))
            .and_then(|x| x.checked_mul(tokens))
            .ok_or("causal mask shape")?;
        Ok(Self {
            heads,
            tokens,
            length,
            lanes,
        })
    }
    pub fn value_at(&self, i: usize) -> Scalar {
        if i >= self.lanes {
            return Scalar::new(0);
        }
        let row = i / self.tokens;
        let (h, q, k) = (row / self.tokens, row % self.tokens, i % self.tokens);
        Scalar::new(u64::from(
            h < self.heads && q < self.length && k < self.length && k <= q,
        ))
    }
    pub fn evaluate(&self, point: &[Scalar]) -> Result<Scalar, &'static str> {
        if (1usize.checked_shl(point.len() as u32)) != Some(self.lanes) {
            return Err("causal mask point");
        }
        zkie_core::protocols::tensor::public::evaluate(point, |i| self.value_at(i))
    }
}

/// Padded [head, token] mask for active rows.
#[derive(Clone, Copy)]
pub struct ActiveRows {
    heads: usize,
    tokens: usize,
    length: usize,
    lanes: usize,
}
impl ActiveRows {
    pub fn new(heads: usize, tokens: usize, length: usize) -> Result<Self, &'static str> {
        if heads == 0 || !tokens.is_power_of_two() || length == 0 || length > tokens {
            return Err("active row shape");
        }
        let lanes = heads
            .checked_next_power_of_two()
            .and_then(|h| h.checked_mul(tokens))
            .ok_or("active row shape")?;
        Ok(Self {
            heads,
            tokens,
            length,
            lanes,
        })
    }
    pub fn value_at(&self, i: usize) -> Scalar {
        Scalar::new(u64::from(
            i < self.lanes && i / self.tokens < self.heads && i % self.tokens < self.length,
        ))
    }
    pub fn evaluate(&self, point: &[Scalar]) -> Result<Scalar, &'static str> {
        if (1usize.checked_shl(point.len() as u32)) != Some(self.lanes) {
            return Err("active row point");
        }
        zkie_core::protocols::tensor::public::evaluate(point, |i| self.value_at(i))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn boolean_point(index: usize, variables: usize) -> Vec<Scalar> {
        (0..variables)
            .map(|i| Scalar::new(((index >> i) & 1) as u64))
            .collect()
    }
    #[test]
    fn causal_and_active_rules_cover_padding_and_axis_order() {
        let causal = CausalMask::new(3, 4, 3).unwrap();
        let active = ActiveRows::new(3, 4, 3).unwrap();
        for h in 0..4 {
            for q in 0..4 {
                for k in 0..4 {
                    let index = (h * 4 + q) * 4 + k;
                    let expected = Scalar::new(u64::from(h < 3 && q < 3 && k < 3 && k <= q));
                    assert_eq!(causal.value_at(index), expected);
                    assert_eq!(causal.evaluate(&boolean_point(index, 6)).unwrap(), expected);
                }
            }
        }
        for h in 0..4 {
            for q in 0..4 {
                let index = h * 4 + q;
                let expected = Scalar::new(u64::from(h < 3 && q < 3));
                assert_eq!(active.value_at(index), expected);
                assert_eq!(active.evaluate(&boolean_point(index, 4)).unwrap(), expected);
            }
        }
        assert!(causal.evaluate(&boolean_point(0, 5)).is_err());
        assert!(CausalMask::new(3, 4, 5).is_err());
    }
}
