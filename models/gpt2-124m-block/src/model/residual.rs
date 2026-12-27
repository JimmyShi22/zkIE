//! Request-bound residual addition using a shared public input.
use super::block::Input;
use crate::config::{input_min, Config};
use zkie_graph::node::op_node::linear::Linear;

#[derive(Clone, Copy)]
pub(crate) struct Residual {
    pub tokens: usize,
    pub input_fraction: u8,
    pub output_fraction: u8,
    pub input_min: i64,
    pub input_max: i64,
    pub scale: u64,
    pub output_abs: i64,
}
impl Residual {
    pub fn new(tokens: usize, projection: &Linear, input: Config) -> Result<Self, &'static str> {
        crate::config::validate_layer_norm(input, 768)?;
        let input_fraction = u8::try_from(input.fx).map_err(|_| "residual precision")?;
        let output_fraction = projection.config().output_fraction_bits;
        let shift = output_fraction
            .checked_sub(input_fraction)
            .ok_or("residual precision")?;
        let scale = 1u64.checked_shl(u32::from(shift)).ok_or("residual scale")?;
        let min = input_min(input);
        let max = -min - 1;
        let bound = zkie_graph::node::op_node::add::relation::checked_scaled_bound(
            min,
            max,
            projection.bounds().output_abs,
            scale,
        )?;
        Ok(Self {
            tokens,
            input_fraction,
            output_fraction,
            input_min: min,
            input_max: max,
            scale,
            output_abs: bound,
        })
    }
    pub fn check_public(&self, input: &Input, output: &[i64]) -> Result<(), &'static str> {
        let valid = input.0.len();
        if valid == 0
            || valid > self.tokens
            || output.len() != self.tokens * 768
            || output[valid * 768..].iter().any(|v| *v != 0)
            || output
                .iter()
                .any(|v| i128::from(*v).abs() > i128::from(self.output_abs))
            || input.0.iter().any(|row| {
                row.len() != 768
                    || row
                        .iter()
                        .any(|v| *v < self.input_min || *v > self.input_max)
            })
        {
            return Err("residual public domain or padding");
        }
        Ok(())
    }
    pub fn compute(&self, input: &Input, projected: &[i64]) -> Result<Vec<i64>, &'static str> {
        let valid = input.0.len();
        if valid == 0
            || valid > self.tokens
            || projected.len() != self.tokens * 768
            || projected[valid * 768..].iter().any(|v| *v != 0)
            || input.0.iter().any(|row| {
                row.len() != 768
                    || row
                        .iter()
                        .any(|v| *v < self.input_min || *v > self.input_max)
            })
        {
            return Err("residual input or padding");
        }
        let mut out = vec![0; projected.len()];
        for (row, xs) in input.0.iter().enumerate() {
            for (feature, x) in xs.iter().enumerate() {
                let i = row * 768 + feature;
                let y = i128::from(*x) * i128::from(self.scale) + i128::from(projected[i]);
                if y.abs() > i128::from(self.output_abs) {
                    return Err("residual output bound");
                }
                out[i] = i64::try_from(y).map_err(|_| "residual output overflow")?;
            }
        }
        Ok(out)
    }
}
