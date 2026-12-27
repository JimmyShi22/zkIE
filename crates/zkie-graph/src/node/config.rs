//! Model-supplied instance configuration, checked and frozen before graph use.
//! These static declarations do not replace proofs of runtime value ranges.
use crate::numeric::contract::{Rounding, CENTERED_MAX};
use std::collections::BTreeSet;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Parameter {
    /// Signed centered integer representation; scale is exactly 2^-fraction_bits.
    Fixed {
        total_bits: u8,
        fraction_bits: u8,
        min: i64,
        max: i64,
        rounding: Rounding,
    },
    Unsigned(u64),
    Signed(i64),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeConfig {
    pub instance: u64,
    pub relation: String,
    pub parameters: Vec<(String, Parameter)>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConfigError {
    Empty,
    DuplicateNode,
    DuplicateParameter,
    InvalidPrecision,
    InvalidRange,
    Coverage,
    Relation,
}
/// Opaque, canonically ordered representation. There is no mutating accessor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrozenNodeConfigs {
    nodes: Vec<NodeConfig>,
    canonical: Vec<u8>,
}
fn frame(out: &mut Vec<u8>, value: &[u8]) {
    out.extend((value.len() as u64).to_le_bytes());
    out.extend(value);
}
impl FrozenNodeConfigs {
    pub fn compile(mut nodes: Vec<NodeConfig>) -> Result<Self, ConfigError> {
        if nodes.is_empty() {
            return Err(ConfigError::Empty);
        }
        nodes.sort_by_key(|n| n.instance);
        let mut seen = BTreeSet::new();
        let mut out = b"zkie-node-config-v1".to_vec();
        out.extend((nodes.len() as u64).to_le_bytes());
        for node in &mut nodes {
            if node.relation.is_empty() || node.parameters.is_empty() {
                return Err(ConfigError::Empty);
            }
            if !seen.insert(node.instance) {
                return Err(ConfigError::DuplicateNode);
            }
            node.parameters.sort_by(|a, b| a.0.cmp(&b.0));
            out.extend(node.instance.to_le_bytes());
            frame(&mut out, node.relation.as_bytes());
            out.extend((node.parameters.len() as u64).to_le_bytes());
            let mut names = BTreeSet::new();
            for (name, value) in &node.parameters {
                if name.is_empty() {
                    return Err(ConfigError::Empty);
                }
                if !names.insert(name) {
                    return Err(ConfigError::DuplicateParameter);
                }
                frame(&mut out, name.as_bytes());
                match value {
                    Parameter::Fixed {
                        total_bits,
                        fraction_bits,
                        min,
                        max,
                        rounding,
                    } => {
                        if *total_bits == 0 || *total_bits > 64 || fraction_bits >= total_bits {
                            return Err(ConfigError::InvalidPrecision);
                        }
                        let max_signed = (1i128 << (*total_bits - 1)) - 1;
                        let min_signed = -max_signed - 1;
                        if min > max
                            || i128::from(*min) < min_signed
                            || i128::from(*max) > max_signed
                            || i128::from(*min) < -CENTERED_MAX
                            || i128::from(*max) > CENTERED_MAX
                        {
                            return Err(ConfigError::InvalidRange);
                        }
                        out.push(0);
                        out.push(*total_bits);
                        out.push(*fraction_bits);
                        out.extend(min.to_le_bytes());
                        out.extend(max.to_le_bytes());
                        out.push(match rounding {
                            Rounding::Exact => 0,
                            Rounding::NearestTiesEven => 1,
                            Rounding::NearestTiesPositiveInfinity => 2,
                            Rounding::Floor => 3,
                        });
                    }
                    Parameter::Unsigned(v) => {
                        out.push(1);
                        out.extend(v.to_le_bytes());
                    }
                    Parameter::Signed(v) => {
                        out.push(2);
                        out.extend(v.to_le_bytes());
                    }
                }
            }
        }
        Ok(Self {
            nodes,
            canonical: out,
        })
    }
    pub fn require_instances(&self, instances: &[u64]) -> Result<(), ConfigError> {
        let expected: BTreeSet<_> = instances.iter().copied().collect();
        if expected.len() != instances.len()
            || expected.len() != self.nodes.len()
            || self.nodes.iter().any(|n| !expected.contains(&n.instance))
        {
            return Err(ConfigError::Coverage);
        }
        Ok(())
    }
    pub fn require_relations(&self, relations: &[(u64, &[u8])]) -> Result<(), ConfigError> {
        let ids: Vec<_> = relations.iter().map(|(id, _)| *id).collect();
        self.require_instances(&ids)?;
        for (id, relation) in relations {
            let n = self
                .nodes
                .iter()
                .find(|n| n.instance == *id)
                .ok_or(ConfigError::Coverage)?;
            if n.relation.as_bytes() != *relation {
                return Err(ConfigError::Relation);
            }
        }
        Ok(())
    }
    pub fn nodes(&self) -> &[NodeConfig] {
        &self.nodes
    }
    pub fn canonical_bytes(&self) -> &[u8] {
        &self.canonical
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn one() -> NodeConfig {
        NodeConfig {
            instance: 1,
            relation: "mul".into(),
            parameters: vec![(
                "x".into(),
                Parameter::Fixed {
                    total_bits: 9,
                    fraction_bits: 4,
                    min: 0,
                    max: 255,
                    rounding: Rounding::Exact,
                },
            )],
        }
    }
    #[test]
    fn permits_wide_signed_config_only_inside_centered_field() {
        let mut node = one();
        node.parameters[0].1 = Parameter::Fixed {
            total_bits: 64,
            fraction_bits: 51,
            min: -6_576_731_853_854_605_312,
            max: 6_576_731_853_854_605_312,
            rounding: Rounding::Exact,
        };
        assert!(FrozenNodeConfigs::compile(vec![node.clone()]).is_ok());
        node.parameters[0].1 = Parameter::Fixed {
            total_bits: 64,
            fraction_bits: 51,
            min: 0,
            max: i64::MAX,
            rounding: Rounding::Exact,
        };
        assert!(matches!(
            FrozenNodeConfigs::compile(vec![node]),
            Err(ConfigError::InvalidRange)
        ));
    }
    #[test]
    fn rejects_bad_or_ambiguous_configuration() {
        assert!(matches!(
            FrozenNodeConfigs::compile(vec![]),
            Err(ConfigError::Empty)
        ));
        assert!(matches!(
            FrozenNodeConfigs::compile(vec![one(), one()]),
            Err(ConfigError::DuplicateNode)
        ));
        let frozen = FrozenNodeConfigs::compile(vec![one()]).unwrap();
        assert!(frozen.require_instances(&[1]).is_ok());
        assert!(frozen.require_relations(&[(1, b"mul")]).is_ok());
        assert!(matches!(
            frozen.require_relations(&[(1, b"add")]),
            Err(ConfigError::Relation)
        ));
        assert!(matches!(
            frozen.require_instances(&[1, 2]),
            Err(ConfigError::Coverage)
        ));
        let mut x = one();
        x.parameters.push(x.parameters[0].clone());
        assert!(matches!(
            FrozenNodeConfigs::compile(vec![x]),
            Err(ConfigError::DuplicateParameter)
        ));
        let mut x = one();
        x.parameters[0].1 = Parameter::Fixed {
            total_bits: 8,
            fraction_bits: 8,
            min: 0,
            max: 1,
            rounding: Rounding::Exact,
        };
        assert!(matches!(
            FrozenNodeConfigs::compile(vec![x]),
            Err(ConfigError::InvalidPrecision)
        ));
        let mut x = one();
        x.parameters[0].1 = Parameter::Fixed {
            total_bits: 8,
            fraction_bits: 3,
            min: 0,
            max: 128,
            rounding: Rounding::Exact,
        };
        assert!(matches!(
            FrozenNodeConfigs::compile(vec![x]),
            Err(ConfigError::InvalidRange)
        ));
    }
}
