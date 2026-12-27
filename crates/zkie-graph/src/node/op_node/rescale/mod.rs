//! Explicit fixed-point conversion using existing linear and floor relations.
use crate::node::op_node::constant_floor::ConstantFloor;
use crate::node::support::*;
use zkie_core::protocols::division::constant_floor::Config as FloorConfig;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Conversion {
    ExactUp { shift: u8, min: i64, width: u8 },
    FloorDown(FloorConfig),
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct ExactUpProof {
    root: Commitment,
    range: zkie_core::protocols::range::Proof,
    opening: Opening,
    value: Scalar,
}

impl Conversion {
    /// Check a producer range against the constrained quotient/remainder range.
    /// This does not prove either range; the producer and conversion proofs must
    /// separately authenticate them.
    pub fn validate_linked_source(
        &self,
        source_min: i64,
        source_max: i64,
    ) -> Result<(), &'static str> {
        let Self::FloorDown(c) = self else {
            return Err("linked floor conversion");
        };
        c.validate()?;
        if source_min > source_max {
            return Err("linked source range");
        }
        let d = 1i128 << c.shift;
        let lo = i128::from(c.quotient_min) * d;
        let hi = (i128::from(c.quotient_min) + (1i128 << c.quotient_bits) - 1) * d + d - 1;
        let center = crate::numeric::contract::CENTERED_MAX;
        if i128::from(source_min) < -center
            || i128::from(source_max) > center
            || i128::from(source_min) - hi < -center
            || i128::from(source_max) - lo > center
        {
            return Err("linked floor field wrap");
        }
        Ok(())
    }

    /// Construct Euclidean downscaling from port precision and quotient bounds.
    /// The caller must bind and enforce the resulting numerator range.
    pub fn checked_floor_down(
        source_fraction_bits: u8,
        target_fraction_bits: u8,
        quotient_min: i64,
        quotient_bits: u8,
    ) -> Result<Self, &'static str> {
        let shift = source_fraction_bits
            .checked_sub(target_fraction_bits)
            .ok_or("rescale precision")?;
        if shift == 0 || shift > 62 {
            return Err("rescale shift");
        }
        let numerator_bits = quotient_bits.checked_add(shift).ok_or("rescale width")?;
        if numerator_bits > 62 {
            return Err("rescale width");
        }
        let minimum = i128::from(quotient_min)
            .checked_mul(1i128 << shift)
            .ok_or("rescale bound")?;
        let config = FloorConfig {
            shift,
            numerator_min: i64::try_from(minimum).map_err(|_| "rescale bound")?,
            numerator_bits,
            quotient_min,
            quotient_bits,
        };
        config.validate()?;
        if !config.numerator_range_implied()? {
            return Err("rescale bound");
        }
        Ok(Self::FloorDown(config))
    }
}

pub struct Rescale {
    pub out: Slot,
    pub input: Slot,
    pub source_fraction_bits: u8,
    pub target_fraction_bits: u8,
    pub conversion: Conversion,
}
impl Rescale {
    pub fn validate(&self) -> Result<(), &'static str> {
        match self.conversion {
            Conversion::ExactUp { shift, min, width }
                if shift > 0
                    && shift <= 30
                    && self.source_fraction_bits.checked_add(shift)
                        == Some(self.target_fraction_bits) =>
            {
                zkie_core::protocols::range::checked_bounds(min, width)?;
                let factor = 1i128 << shift;
                let lo = i128::from(min) * factor;
                let hi = (i128::from(min) + (1i128 << width) - 1) * factor;
                let center = crate::numeric::contract::CENTERED_MAX;
                if lo < -center || hi > center {
                    return Err("rescale field wrap");
                }
                Ok(())
            }
            Conversion::FloorDown(c)
                if self.target_fraction_bits.checked_add(c.shift)
                    == Some(self.source_fraction_bits) =>
            {
                c.validate()
            }
            _ => Err("rescale precision"),
        }
    }
    fn floor(&self, config: FloorConfig) -> ConstantFloor {
        ConstantFloor {
            out: self.out,
            numerator: self.input,
            config,
        }
    }
    fn apply_up(
        &self,
        s: &mut State<'_>,
        claim: C,
        input: Scalar,
        shift: u8,
    ) -> Result<(), &'static str> {
        let factor = Scalar::new(1u64 << shift);
        if claim.value != input * factor {
            return Err("rescale relation");
        }
        bind_pair(s.transcript()?, self.input, input);
        s.put(
            self.input,
            C {
                point: claim.point,
                value: input,
            },
        )
    }
}
impl Relation for Rescale {
    fn kind(&self) -> NodeKind {
        NodeKind::Op
    }
    fn output(&self) -> Slot {
        self.out
    }
    fn inputs(&self) -> Vec<Slot> {
        vec![self.input]
    }
    fn numeric_version(&self) -> Option<&'static [u8]> {
        Some(b"rescale-v1")
    }
    fn numeric_configuration(&self) -> Vec<u8> {
        let mut result = vec![self.source_fraction_bits, self.target_fraction_bits];
        match self.conversion {
            Conversion::ExactUp { shift, min, width } => {
                result.extend([0, shift, width]);
                result.extend(min.to_le_bytes());
            }
            Conversion::FloorDown(config) => {
                result.push(1);
                result.extend(self.floor(config).numeric_configuration());
            }
        }
        result
    }
    fn validate_numeric_instance(
        &self,
        config: &crate::node::config::NodeConfig,
    ) -> Result<(), &'static str> {
        use crate::node::config::Parameter;
        use crate::numeric::bounds::Bound;
        self.validate()?;
        let fixed = |name: &str| -> Result<Bound, &'static str> {
            match config.parameters.iter().find(|(key, _)| key == name) {
                Some((
                    _,
                    Parameter::Fixed {
                        fraction_bits,
                        min,
                        max,
                        ..
                    },
                )) => Ok(Bound {
                    lo: i128::from(*min),
                    hi: i128::from(*max),
                    frac: *fraction_bits,
                }),
                _ => Err("rescale numeric parameter"),
            }
        };
        let input = fixed("input-0")?;
        let output = fixed("output")?;
        if input.frac != self.source_fraction_bits || output.frac != self.target_fraction_bits {
            return Err("rescale port precision");
        }
        let derived = self.infer_numeric_bounds(&[input], false)?;
        if output.lo > derived.lo || output.hi < derived.hi {
            return Err("rescale output range");
        }
        Ok(())
    }
    fn bind(&self, ctx: &mut Context) {
        ctx.append(b"node-type", b"rescale-v1");
        ctx.append(b"config", &self.numeric_configuration());
    }
    fn infer_numeric_bounds(
        &self,
        inputs: &[crate::numeric::bounds::Bound],
        same: bool,
    ) -> Result<crate::numeric::bounds::Bound, &'static str> {
        use crate::numeric::bounds::{validate_inputs, validate_output, Bound};
        self.validate()?;
        validate_inputs(inputs, same)?;
        if inputs.len() != 1 || inputs[0].frac != self.source_fraction_bits {
            return Err("rescale input precision");
        }
        match self.conversion {
            Conversion::FloorDown(c) => self.floor(c).infer_numeric_bounds(inputs, same),
            Conversion::ExactUp { shift, min, width } => {
                let max = i128::from(min) + (1i128 << width) - 1;
                if inputs[0].lo < i128::from(min) || inputs[0].hi > max {
                    return Err("rescale input range");
                }
                let factor = 1i128 << shift;
                validate_output(Bound {
                    lo: inputs[0].lo.checked_mul(factor).ok_or("rescale overflow")?,
                    hi: inputs[0].hi.checked_mul(factor).ok_or("rescale overflow")?,
                    frac: self.target_fraction_bits,
                })
            }
        }
    }
    fn compute(&self, state: &mut ComputeState) -> Result<(), &'static str> {
        self.validate()?;
        match self.conversion {
            Conversion::FloorDown(c) => self.floor(c).compute(state),
            Conversion::ExactUp { shift, min, width } => {
                let max = i128::from(min) + (1i128 << width) - 1;
                let mut out = Vec::new();
                for value in state.input(self.input)? {
                    let signed = i128::from(to_signed(*value));
                    if signed < i128::from(min) || signed > max {
                        return Err("rescale input range");
                    }
                    let scaled = signed
                        .checked_mul(1i128 << shift)
                        .ok_or("rescale overflow")?;
                    out.push(signed_field(
                        i64::try_from(scaled).map_err(|_| "rescale overflow")?,
                    ));
                }
                state.output(self.out, out)
            }
        }
    }
    fn prove(&self, state: &mut State<'_>) -> Result<Item, &'static str> {
        self.validate()?;
        match self.conversion {
            Conversion::FloorDown(c) => self.floor(c).prove(state),
            Conversion::ExactUp { shift, min, width } => {
                let claim = state.take(self.out)?;
                let table = state.table(self.input)?.to_vec();
                let values: Vec<_> = table.iter().copied().map(to_signed).collect();
                let b = state.backend;
                let (root, data) = b
                    .commit(&table, &mut b.context())
                    .map_err(|_| "rescale commit")?;
                let range = zkie_core::protocols::range::prove(
                    &crate::node::data_node::GraphBoundary,
                    b,
                    &root,
                    data.clone(),
                    &values,
                    min,
                    width,
                )?;
                let ctx = state.transcript()?;
                b.bind_commitment(&root, ctx).map_err(|_| "rescale bind")?;
                let (opening, value) = crate::node::data_node::whir_open(
                    b,
                    DataKind::Dynamic,
                    &root,
                    data,
                    &claim.point,
                    ctx,
                )?;
                self.apply_up(state, claim, value, shift)?;
                Ok(Rc::new(ExactUpProof {
                    root,
                    range,
                    opening,
                    value,
                }))
            }
        }
    }
    fn verify(&self, state: &mut State<'_>, proof: &dyn Any) -> Result<(), &'static str> {
        self.validate()?;
        match self.conversion {
            Conversion::FloorDown(c) => self.floor(c).verify(state, proof),
            Conversion::ExactUp { shift, min, width } => {
                let proof = proof
                    .downcast_ref::<ExactUpProof>()
                    .ok_or("rescale proof")?;
                let claim = state.take(self.out)?;
                let b = state.backend;
                zkie_core::protocols::range::verify(
                    &crate::node::data_node::GraphBoundary,
                    b,
                    &proof.root,
                    min,
                    width,
                    &proof.range,
                )?;
                let ctx = state.transcript()?;
                b.bind_commitment(&proof.root, ctx)
                    .map_err(|_| "rescale bind")?;
                crate::node::data_node::whir_verify(
                    b,
                    DataKind::Dynamic,
                    &proof.root,
                    &claim.point,
                    &proof.value,
                    &proof.opening,
                    ctx,
                )?;
                self.apply_up(state, claim, proof.value, shift)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::config::{NodeConfig, Parameter};
    use crate::numeric::contract::Rounding;

    fn fixed(frac: u8, min: i64, max: i64) -> Parameter {
        Parameter::Fixed {
            total_bits: 16,
            fraction_bits: frac,
            min,
            max,
            rounding: Rounding::Exact,
        }
    }

    #[test]
    fn checked_floor_configuration_derives_q51_to_q12_and_rejects_invalid_widths() {
        let conversion = Conversion::checked_floor_down(51, 12, -(1 << 18), 19).unwrap();
        let Conversion::FloorDown(c) = conversion else {
            panic!("wrong conversion");
        };
        assert_eq!(c.shift, 39);
        assert_eq!(c.numerator_min, -(1i64 << 57));
        assert_eq!(c.numerator_bits, 58);
        assert_eq!(c.numerator_range_implied(), Ok(true));
        assert!(conversion
            .validate_linked_source(-6607186510783447040, 6607186510783447040)
            .is_ok());
        assert!(conversion
            .validate_linked_source(i64::MIN, i64::MAX)
            .is_err());
        assert!(Conversion::checked_floor_down(12, 51, -1, 2).is_err());
        assert!(Conversion::checked_floor_down(51, 51, -1, 2).is_err());
        assert!(Conversion::checked_floor_down(63, 0, -1, 2).is_err());
        assert!(Conversion::checked_floor_down(51, 12, -1, 24).is_err());
    }

    #[test]
    fn frozen_instance_rejects_wrong_precision_and_ranges() {
        let node = Rescale {
            out: Slot(1),
            input: Slot(0),
            source_fraction_bits: 12,
            target_fraction_bits: 8,
            conversion: Conversion::FloorDown(FloorConfig {
                shift: 4,
                numerator_min: -1024,
                numerator_bits: 11,
                quotient_min: -64,
                quotient_bits: 7,
            }),
        };
        let mut config = NodeConfig {
            instance: 1,
            relation: "rescale-v1".into(),
            parameters: vec![
                ("input-0".into(), fixed(12, -1024, 1023)),
                ("output".into(), fixed(8, -64, 63)),
            ],
        };
        assert!(node.validate_numeric_instance(&config).is_ok());
        config.parameters[0].1 = fixed(11, -1024, 1023);
        assert_eq!(
            node.validate_numeric_instance(&config),
            Err("rescale port precision")
        );
        config.parameters[0].1 = fixed(12, -1025, 1023);
        assert!(node.validate_numeric_instance(&config).is_err());
        config.parameters[0].1 = fixed(12, -1024, 1023);
        config.parameters[1].1 = fixed(8, -63, 63);
        assert_eq!(
            node.validate_numeric_instance(&config),
            Err("rescale output range")
        );
    }
}

pub mod reciprocal_product;

pub mod linked;

pub mod floor;

pub mod nearest_even;
