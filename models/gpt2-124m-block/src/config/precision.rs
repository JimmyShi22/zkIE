pub(crate) const INPUT_CHUNK_BITS: usize = 8;
pub(crate) const BACKEND_VARIABLES: usize = 20;
pub const FEATURES: usize = 768;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub range_strategy: zkie_core::protocols::range::strategy::Strategy,
    pub requantization: zkie_core::protocols::division::constant_floor::Rounding,
    pub fx: u32,
    pub input_bits: u8,
    pub sqrt_bits: u8,
    pub fg: u32,
    pub fb: u32,
    pub fy: u32,
    pub k: u32,
    pub epsilon: u128,
    pub target: u128,
    pub l_min: u128,
}
pub fn q8_config() -> Config {
    Config {
        range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
        requantization: zkie_core::protocols::division::constant_floor::Rounding::Floor,
        fx: 8,
        input_bits: 12,
        sqrt_bits: 40,
        fg: 8,
        fb: 8,
        fy: 8,
        k: 8,
        epsilon: 503,
        target: 1816186,
        l_min: 64,
    }
}
pub fn q12_config() -> Config {
    Config {
        range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
        requantization: zkie_core::protocols::division::constant_floor::Rounding::Floor,
        fx: 12,
        input_bits: 16,
        sqrt_bits: 40,
        fg: 12,
        fb: 12,
        fy: 12,
        k: 12,
        epsilon: 128849,
        target: 464943848,
        l_min: 64,
    }
}
/// Independent LN2 instance: Q12 values with an explicitly constrained 19-bit input.
pub fn ln2_q12_config() -> Config {
    Config {
        input_bits: 19,
        sqrt_bits: 48,
        ..q12_config()
    }
}
/// Validate the fixed-point contract consumed by the shared A relation.
/// Reject unsupported combinations before deriving shifts or integer bounds.
pub fn validate_layer_norm(c: Config, features: usize) -> Result<(), &'static str> {
    if features == 0
        || features > 4096
        || !(2..=24).contains(&c.input_bits)
        || !(8..=24).contains(&c.fx)
        || c.fx != c.fg
        || c.fx != c.fb
        || c.fx != c.fy
        || c.fx != c.k
        || c.epsilon == 0
        || c.target == 0
        || c.l_min == 0
        || c.target / c.l_min == 0
    {
        return Err("layer norm precision");
    }
    zkie_core::protocols::division::integer_sqrt::ranges(c.sqrt_bits)?;
    let span = (1u128 << c.input_bits) - 1;
    // For an integer floor mean, sum((x-a)^2) is at most the real
    // variance maximum plus one unit per feature.
    let variance = (features as u128)
        .checked_mul(span.checked_mul(span).ok_or("layer norm variance")?)
        .and_then(|v| v.checked_add(3))
        .map(|v| v / 4)
        .and_then(|v| v.checked_add(features as u128))
        .and_then(|v| v.checked_add(c.epsilon))
        .ok_or("layer norm variance")?;
    let sqrt_capacity = 1u128
        .checked_shl(u32::from(c.sqrt_bits))
        .ok_or("layer norm sqrt width")?;
    if variance >= sqrt_capacity || variance > i64::MAX as u128 {
        return Err("layer norm variance range");
    }
    let b_bits = b_width(c);
    if b_bits == 0 || b_bits > 61 {
        return Err("layer norm scale range");
    }
    floor_config(c)?.validate()?;
    Ok(())
}
pub fn input_width(c: Config) -> u8 {
    c.input_bits
}
pub fn input_min(c: Config) -> i64 {
    -(1i64 << (input_width(c) - 1))
}
pub fn b_width(c: Config) -> u8 {
    (128 - (c.target / c.l_min).leading_zeros()) as u8
}
pub fn floor_config(
    c: Config,
) -> Result<zkie_core::protocols::division::constant_floor::Config, &'static str> {
    let scale = 1u128.checked_shl(c.k).ok_or("scale")?;
    let input_delta = (1u128 << input_width(c)) - 1;
    let bmax = (1u128 << b_width(c)) - 1;
    let first = input_delta.checked_mul(bmax).ok_or("bound")?;
    let z = (first + scale - 1) / scale;
    let weight = 4096u128
        .checked_shl(c.fg.checked_sub(8).ok_or("precision")?)
        .ok_or("weight")?;
    let second = z.checked_mul(weight).ok_or("bound")?;
    let maxnum = first.max(second);
    let maxquot = (maxnum + scale - 1) / scale;
    let width = |v: u128| -> Result<u8, &'static str> {
        let w = (129 - v.leading_zeros()) as u8;
        if !(2..=62).contains(&w) {
            Err("width")
        } else {
            Ok(w)
        }
    };
    let n = width(maxnum)?;
    let q = width(maxquot)?;
    Ok(zkie_core::protocols::division::constant_floor::Config {
        offset: c.requantization.offset(c.k as u8)?,
        shift: c.k as u8,
        numerator_min: -(1i64 << (n - 1)),
        numerator_bits: n,
        range_strategy: c.range_strategy,
        quotient_min: -(1i64 << (q - 1)),
        quotient_bits: q,
    })
}
pub fn output_limit(c: Config) -> i64 {
    let x = (1i128 << input_width(c)) - 1;
    let b = (1i128 << b_width(c)) - 1;
    let z = (x * b + (1i128 << c.k) - 1) >> c.k;
    let weight = 4096i128 << (c.fg - 8);
    let previous = ((z * weight + (1i128 << c.fg) - 1) >> c.fg) as i64 + weight as i64;
    let derived = zkie_graph::node::op_node::layer_norm::normalized_affine_bound(
        c.target,
        c.k,
        weight as u128,
        weight as u128,
    )
    .expect("validated LayerNorm capacity");
    previous.min(derived)
}

/// Explicit numeric specification for the output projection instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutputProjectionPrecision {
    pub context_fraction_bits: u8,
    pub rescale_shift: u8,
    pub weight_fraction_bits: u8,
    pub output_fraction_bits: u8,
    pub numerator_bits: u8,
    pub quotient_bits: u8,
    pub quality_budget_numerator: u64,
    pub quality_budget_denominator: u64,
}
pub fn output_projection_q51() -> OutputProjectionPrecision {
    OutputProjectionPrecision {
        context_fraction_bits: 44,
        rescale_shift: 5,
        weight_fraction_bits: 12,
        output_fraction_bits: 51,
        numerator_bits: 49,
        quotient_bits: 44,
        quality_budget_numerator: 1,
        quality_budget_denominator: 64,
    }
}

/// Q44 context multiplied by Q7 weights, without dynamic rescaling.
pub fn output_projection_q51_q7() -> OutputProjectionPrecision {
    OutputProjectionPrecision {
        context_fraction_bits: 44,
        rescale_shift: 0,
        weight_fraction_bits: 7,
        output_fraction_bits: 51,
        numerator_bits: 49,
        quotient_bits: 49,
        quality_budget_numerator: 1,
        quality_budget_denominator: 64,
    }
}

/// No dynamic rescale: P[Qf] × V[Q24] × W[Q12] gives Q(f+36).
pub fn output_projection_natural(
    probability_bits: u8,
) -> Result<OutputProjectionPrecision, &'static str> {
    if !(10..=20).contains(&probability_bits) {
        return Err("unsupported probability precision");
    }
    Ok(OutputProjectionPrecision {
        context_fraction_bits: probability_bits + 24,
        rescale_shift: 0,
        weight_fraction_bits: 12,
        output_fraction_bits: probability_bits + 36,
        numerator_bits: probability_bits + 29,
        quotient_bits: probability_bits + 29,
        quality_budget_numerator: 1,
        quality_budget_denominator: 64,
    })
}

#[cfg(test)]
mod layer_norm_tests {
    use super::*;

    #[test]
    fn separate_instances_accept_valid_ranges_and_reject_inconsistent_precision() {
        for config in [q8_config(), q12_config(), ln2_q12_config()] {
            assert!(validate_layer_norm(config, FEATURES).is_ok());
            let layout = crate::graph::Layout::new(2, FEATURES).unwrap();
            assert!(crate::graph::op(layout, config).is_ok());
        }
        let mut bad = q12_config();
        bad.fg = 11;
        assert_eq!(
            validate_layer_norm(bad, FEATURES),
            Err("layer norm precision")
        );
        let mut bad = ln2_q12_config();
        bad.sqrt_bits = 40;
        assert_eq!(
            validate_layer_norm(bad, FEATURES),
            Err("layer norm variance range")
        );
        let mut bad = q12_config();
        bad.l_min = 0;
        assert_eq!(
            validate_layer_norm(bad, FEATURES),
            Err("layer norm precision")
        );
        let mut bad = q12_config();
        bad.input_bits = 0;
        assert_eq!(
            validate_layer_norm(bad, FEATURES),
            Err("layer norm precision")
        );
    }
}

/// Frozen precision for natural linear projection. Bias is exactly aligned
/// to the product scale; no runtime rounding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LinearPrecision {
    pub input_fraction_bits: u8,
    pub weight_fraction_bits: u8,
    pub bias_fraction_bits: u8,
    pub output_fraction_bits: u8,
    pub quality_budget_numerator: u64,
    pub quality_budget_denominator: u64,
}
pub fn mlp_projection_q24() -> LinearPrecision {
    LinearPrecision {
        input_fraction_bits: 12,
        weight_fraction_bits: 12,
        bias_fraction_bits: 12,
        output_fraction_bits: 24,
        quality_budget_numerator: 1,
        quality_budget_denominator: 1,
    }
}

pub fn mlp_output_q26() -> LinearPrecision {
    LinearPrecision {
        input_fraction_bits: 14,
        weight_fraction_bits: 12,
        bias_fraction_bits: 12,
        output_fraction_bits: 26,
        quality_budget_numerator: 1,
        quality_budget_denominator: 1,
    }
}

#[cfg(test)]
mod rounding_contract_tests {
    use super::*;
    use zkie_core::protocols::division::constant_floor::Rounding;
    #[test]
    fn layer_norm_floor_ranges_are_implied_but_offset_crosses_lower_bound() {
        for mut c in [q12_config(), ln2_q12_config()] {
            assert_eq!(c.requantization, Rounding::Floor);
            let floor = floor_config(c).unwrap();
            assert!(floor.numerator_range_implied().unwrap());
            c.requantization = Rounding::NearestTiesPositiveInfinity;
            assert!(!floor_config(c).unwrap().numerator_range_implied().unwrap());
        }
    }
}
