//! Host-side witness assembly for experimental tensor LayerNorm.
//! Producing these arrays does not prove them or bind them to a Model.
use super::{
    reciprocal_compute, reciprocal_instance::Frozen, reciprocal_row_witness, reciprocal_strategy,
};
#[derive(Debug)]
pub struct TensorWitness {
    pub output: Vec<i64>,
    pub unmasked_output: Vec<i64>,
    pub normalized: Vec<i64>,
    pub remainder_limbs: Vec<Vec<i64>>,
    pub split_fragments: Option<[Vec<i64>; 2]>,
    pub mean: Vec<i64>,
    pub reciprocal: Vec<i64>,
    pub mean_remainder: Vec<i64>,
    pub mean_rhs: Vec<Vec<i64>>,
    pub mean_carries: Vec<Vec<i64>>,
    pub row_terminals: Vec<Vec<i64>>,
    /// Witness for zero-input rows used only to fill a smaller PCS row domain.
    pub pcs_padding_row: Option<Vec<i64>>,
}
/// Valid rows must precede zero-padded rows. Output padding is strictly zero;
/// unmasked output retains the per-row affine result for the component relation.
pub fn compute(
    instance: &Frozen,
    x: &[i64],
    gamma: &[i64],
    beta: &[i64],
    tokens: usize,
    valid: usize,
) -> Result<TensorWitness, &'static str> {
    let c = instance.config();
    let p = instance.profile()?;
    let n = c.features;
    if tokens == 0
        || !tokens.is_power_of_two()
        || valid == 0
        || valid > tokens
        || x.len() != tokens.checked_mul(n).ok_or("tensor witness shape")?
        || gamma.len() != n
        || beta.len() != n
        || x[valid * n..].iter().any(|&v| v != 0)
    {
        return Err("tensor witness shape or padding");
    }
    let w = c.limb_bits;
    let r = p.remainder_limbs;
    let mean_bits = (usize::BITS - (n - 1).leading_zeros()) as usize;
    let cols = (usize::from(p.reciprocal_bits) + mean_bits)
        .div_ceil(usize::from(w))
        .max(r)
        .max(usize::from(p.product_shift) / usize::from(w) + 1);
    if cols > 3 {
        return Err("tensor witness mean width");
    }
    let base = 1i128 << w;
    let mask = (1u64 << w) - 1;
    let mut t = TensorWitness {
        output: Vec::with_capacity(tokens * n),
        unmasked_output: Vec::with_capacity(tokens * n),
        normalized: Vec::with_capacity(tokens * n),
        remainder_limbs: vec![Vec::with_capacity(tokens * n); r],
        split_fragments: match instance.strategy() {
            reciprocal_strategy::Strategy::Direct(_) => None,
            reciprocal_strategy::Strategy::Split(_) => Some([
                Vec::with_capacity(tokens * n),
                Vec::with_capacity(tokens * n),
            ]),
        },
        mean: Vec::with_capacity(tokens),
        reciprocal: Vec::with_capacity(tokens),
        mean_remainder: Vec::with_capacity(tokens),
        mean_rhs: vec![Vec::with_capacity(tokens); cols],
        mean_carries: vec![Vec::with_capacity(tokens); cols - 1],
        row_terminals: Vec::new(),
        pcs_padding_row: None,
    };
    let terminal_count = super::reciprocal_row_plan::build(instance)?.terminals.len();
    if tokens < (1usize << zkie_core::pcs::whir::Backend::minimum_num_variables()) {
        let (_, padding) = reciprocal_row_witness::compute_with_terminal_count(
            instance,
            &vec![0; n],
            gamma,
            beta,
            terminal_count,
        )?;
        t.pcs_padding_row = Some(padding);
    }
    for row_index in 0..tokens {
        let (row, terminals) = reciprocal_row_witness::compute_with_terminal_count(
            instance,
            &x[row_index * n..(row_index + 1) * n],
            gamma,
            beta,
            terminal_count,
        )?;
        if t.row_terminals.is_empty() {
            t.row_terminals = vec![Vec::with_capacity(tokens); terminals.len()];
        }
        if terminals.len() != t.row_terminals.len() {
            return Err("tensor witness row shape");
        }
        for (i, v) in terminals.into_iter().enumerate() {
            t.row_terminals[i].push(v);
        }
        let stats = reciprocal_compute::limb_statistics(&row, p.product_shift, w)?;
        let br = u128::from(row.reciprocal) * u128::from(row.mean_remainder);
        let mut carry = 0i128;
        for col in 0..cols {
            let rhs = ((br >> (col * usize::from(w))) & u128::from(mask)) as i64;
            t.mean_rhs[col].push(rhs);
            let rem = if col < r {
                i128::try_from(stats.remainder_sums[col]).map_err(|_| "tensor witness mean")?
            } else {
                0
            };
            let q = if col == usize::from(p.product_shift) / usize::from(w) {
                stats
                    .quotient_sum
                    .checked_mul(1i128 << (usize::from(p.product_shift) % usize::from(w)))
                    .ok_or("tensor witness mean")?
            } else {
                0
            };
            let v = carry
                .checked_add(rem)
                .and_then(|x| x.checked_add(q))
                .and_then(|x| x.checked_sub(i128::from(rhs)))
                .ok_or("tensor witness mean")?;
            if v.rem_euclid(base) != 0 {
                return Err("tensor witness mean relation");
            }
            carry = v.div_euclid(base);
            if col + 1 < cols {
                t.mean_carries[col].push(i64::try_from(carry).map_err(|_| "tensor witness carry")?);
            }
        }
        if carry != 0 {
            return Err("tensor witness mean carry");
        }
        t.mean.push(row.mean);
        t.reciprocal
            .push(i64::try_from(row.reciprocal).map_err(|_| "tensor witness reciprocal")?);
        t.mean_remainder
            .push(i64::try_from(row.mean_remainder).map_err(|_| "tensor witness mean")?);
        for &v in &row.remainder {
            for k in 0..r {
                t.remainder_limbs[k].push(((v >> (k * usize::from(w))) & mask) as i64);
            }
            if let (Some(parts), reciprocal_strategy::Strategy::Split(cfg)) =
                (&mut t.split_fragments, instance.strategy())
            {
                if cfg.split_bits <= w || cfg.split_bits >= 2 * w {
                    return Err("tensor witness split");
                }
                let middle = (v >> w) & mask;
                let lowbits = cfg.split_bits - w;
                parts[0].push((middle & ((1u64 << lowbits) - 1)) as i64);
                parts[1].push((middle >> lowbits) as i64);
            }
        }
        t.normalized.extend_from_slice(&row.normalized);
        t.unmasked_output.extend_from_slice(&row.output);
        if row_index < valid {
            t.output.extend_from_slice(&row.output);
        } else {
            t.output.resize(t.output.len() + n, 0);
        }
    }
    Ok(t)
}
