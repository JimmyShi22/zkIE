pub(crate) const INPUT_CHUNK_BITS: usize = 8;
pub(crate) const BACKEND_VARIABLES: usize = 20;
pub const FEATURES: usize = 768;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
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
        shift: c.k as u8,
        numerator_min: -(1i64 << (n - 1)),
        numerator_bits: n,
        quotient_min: -(1i64 << (q - 1)),
        quotient_bits: q,
    })
}
pub fn output_limit(c: Config) -> i64 {
    let x = (1i128 << input_width(c)) - 1;
    let b = (1i128 << b_width(c)) - 1;
    let z = (x * b + (1i128 << c.k) - 1) >> c.k;
    let weight = 4096i128 << (c.fg - 8);
    ((z * weight + (1i128 << c.fg) - 1) >> c.fg) as i64 + weight as i64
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
