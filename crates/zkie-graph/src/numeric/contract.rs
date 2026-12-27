//! Static numeric contracts and canonical configuration identity.
//!
//! Validation here is compile-time screening, not a range proof. Every
//! verifier still needs constraints authenticating runtime ranges.

use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

/// Largest absolute integer in the centered Goldilocks representation.
pub const CENTERED_MAX: i128 = ((1u128 << 64) - (1u128 << 32)) as i128 / 2;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ErrorBudget {
    pub reference: String,
    pub metric: String,
    pub aggregation: String,
    pub domain: String,
    /// Exact nonnegative rational threshold; no floating-point serialization.
    pub numerator: u64,
    pub denominator: u64,
    pub worst_case: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NumericPort {
    pub node: u64,
    pub port: u64,
    /// Logical axes in major-to-minor order for this encoded data value.
    pub shape: Vec<u64>,
    /// Prefix-valid extents for each axis; padding is part of the encoded table.
    pub valid_shape: Vec<u64>,
    /// Canonical multilinear encoding and axis order.
    pub encoding: String,
    pub min: i64,
    pub max: i64,
    pub total_bits: u8,
    pub fraction_bits: u8,
    pub zero_point: i64,
    pub rounding: Rounding,
    pub conversion: Conversion,
    pub budget: ErrorBudget,
    /// Reviewable source of the range claim, not an authenticated proof.
    pub evidence: String,
}
/// A frozen logical data identity and its encoded representation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DataSpec {
    pub node: u64,
    pub source: DataSource,
    pub shape: Vec<u64>,
    pub valid_shape: Vec<u64>,
    pub encoding: String,
    pub total_bits: u8,
    pub fraction_bits: u8,
    pub zero_point: i64,
    pub min: i64,
    pub max: i64,
    pub rounding: Rounding,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DataSource {
    Static,
    Dynamic,
    Public,
    /// External virtual producer, whose claim must close in the enclosing graph.
    Deferred,
    Virtual {
        producer_port: u64,
    },
}
impl DataSpec {
    fn append(&self, bytes: &mut Vec<u8>) {
        bytes.extend(self.node.to_le_bytes());
        match self.source {
            DataSource::Static => bytes.push(0),
            DataSource::Dynamic => bytes.push(1),
            DataSource::Public => bytes.push(3),
            DataSource::Deferred => bytes.push(4),
            DataSource::Virtual { producer_port } => {
                bytes.push(2);
                bytes.extend(producer_port.to_le_bytes());
            }
        }
        bytes.extend((self.shape.len() as u64).to_le_bytes());
        for n in &self.shape {
            bytes.extend(n.to_le_bytes());
        }
        bytes.extend((self.valid_shape.len() as u64).to_le_bytes());
        for n in &self.valid_shape {
            bytes.extend(n.to_le_bytes());
        }
        frame(bytes, self.encoding.as_bytes());
        bytes.extend([self.total_bits, self.fraction_bits]);
        bytes.extend(self.zero_point.to_le_bytes());
        bytes.extend(self.min.to_le_bytes());
        bytes.extend(self.max.to_le_bytes());
        bytes.push(match self.rounding {
            Rounding::Exact => 0,
            Rounding::NearestTiesEven => 1,
            Rounding::NearestTiesPositiveInfinity => 2,
            Rounding::Floor => 3,
        });
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rounding {
    Exact,
    NearestTiesEven,
    NearestTiesPositiveInfinity,
    Floor,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Conversion {
    Identity,
    ExactScale { multiplier: u64 },
    Requantize { divisor: u64 },
}
#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Empty,
    DuplicatePort,
    InvalidRange,
    InvalidShape,
    InvalidPrecision,
    InvalidBudget,
    InvalidConversion,
    PortCoverage,
    Topology,
}

impl NumericPort {
    pub fn validate(&self) -> Result<(), Error> {
        if self.shape.is_empty()
            || self.shape.iter().any(|&n| n == 0)
            || self.valid_shape.len() != self.shape.len()
            || self
                .valid_shape
                .iter()
                .zip(&self.shape)
                .any(|(&valid, &total)| valid == 0 || valid > total)
            || self.encoding.is_empty()
            || self
                .shape
                .iter()
                .try_fold(1u64, |a, &b| a.checked_mul(b))
                .is_none()
        {
            return Err(Error::InvalidShape);
        }
        if self.total_bits == 0 || self.total_bits > 64 || self.fraction_bits >= self.total_bits {
            return Err(Error::InvalidPrecision);
        }
        let limit = 1i128 << (self.total_bits - 1);
        if self.min > self.max
            || i128::from(self.min) < -limit
            || i128::from(self.max) >= limit
            || i128::from(self.zero_point) < -limit
            || i128::from(self.zero_point) >= limit
            || i128::from(self.min) < -CENTERED_MAX
            || i128::from(self.max) > CENTERED_MAX
        {
            return Err(Error::InvalidRange);
        }
        if self.budget.denominator == 0
            || self.budget.reference.is_empty()
            || self.budget.metric.is_empty()
            || self.budget.aggregation.is_empty()
            || self.budget.domain.is_empty()
            || self.evidence.is_empty()
        {
            return Err(Error::InvalidBudget);
        }
        match (self.conversion, self.rounding) {
            (Conversion::ExactScale { multiplier: 0 }, _)
            | (Conversion::Requantize { divisor: 0 }, _) => Err(Error::InvalidConversion),
            (Conversion::Requantize { .. }, Rounding::Exact) => Err(Error::InvalidConversion),
            (Conversion::ExactScale { multiplier }, _) => {
                let lo = i128::from(self.min) * i128::from(multiplier);
                let hi = i128::from(self.max) * i128::from(multiplier);
                if lo < -CENTERED_MAX || hi > CENTERED_MAX {
                    Err(Error::InvalidRange)
                } else {
                    Ok(())
                }
            }
            _ => Ok(()),
        }
    }
    fn append(&self, b: &mut Vec<u8>, include_shape: bool) {
        b.extend(self.node.to_le_bytes());
        b.extend(self.port.to_le_bytes());
        if include_shape {
            b.extend((self.shape.len() as u64).to_le_bytes());
            for axis in &self.shape {
                b.extend(axis.to_le_bytes());
            }
            b.extend((self.valid_shape.len() as u64).to_le_bytes());
            for axis in &self.valid_shape {
                b.extend(axis.to_le_bytes());
            }
        }
        frame(b, self.encoding.as_bytes());
        b.extend(self.min.to_le_bytes());
        b.extend(self.max.to_le_bytes());
        b.push(self.total_bits);
        b.push(self.fraction_bits);
        b.extend(self.zero_point.to_le_bytes());
        b.push(match self.rounding {
            Rounding::Exact => 0,
            Rounding::NearestTiesEven => 1,
            Rounding::NearestTiesPositiveInfinity => 2,
            Rounding::Floor => 3,
        });
        match self.conversion {
            Conversion::Identity => {
                b.push(0);
                b.extend(0u64.to_le_bytes());
            }
            Conversion::ExactScale { multiplier } => {
                b.push(1);
                b.extend(multiplier.to_le_bytes());
            }
            Conversion::Requantize { divisor } => {
                b.push(2);
                b.extend(divisor.to_le_bytes());
            }
        }
        for s in [
            &self.budget.reference,
            &self.budget.metric,
            &self.budget.aggregation,
            &self.budget.domain,
            &self.evidence,
        ] {
            frame(b, s.as_bytes());
        }
        b.extend(self.budget.numerator.to_le_bytes());
        b.extend(self.budget.denominator.to_le_bytes());
        b.push(u8::from(self.budget.worst_case));
    }
}
fn frame(b: &mut Vec<u8>, s: &[u8]) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s);
}

/// Approved model/topology, protocol versions, static commitment references,
/// mask/selection rules and relation implementations are verifier-owned
/// canonical byte strings. Their semantic completeness is a review obligation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledSpec {
    /// v1.5: each numeric port refers to its authoritative DataNode shape.
    /// None preserves the legacy canonical encoding for older model crates.
    pub shape_authority: Option<Vec<(u64, u64)>>,
    pub approved_graph: Vec<u8>,
    pub model: Vec<u8>,
    pub relation_versions: Vec<u8>,
    pub static_commitments: Vec<u8>,
    pub rules: Vec<u8>,
    pub node_configs: crate::node::config::FrozenNodeConfigs,
    pub data_nodes: Vec<DataSpec>,
    pub ports: Vec<NumericPort>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ProofDagId(pub [u8; 32]);
impl CompiledSpec {
    pub fn id(&self) -> Result<ProofDagId, Error> {
        if self.approved_graph.is_empty()
            || self.model.is_empty()
            || self.relation_versions.is_empty()
            || self.static_commitments.is_empty()
            || self.rules.is_empty()
            || self.ports.is_empty()
        {
            return Err(Error::Empty);
        }
        let mut seen = BTreeSet::new();
        for p in &self.ports {
            p.validate()?;
            if !seen.insert((p.node, p.port)) {
                return Err(Error::DuplicatePort);
            }
        }
        let mut ports: Vec<_> = self.ports.iter().collect();
        ports.sort_by_key(|p| (p.node, p.port));
        if let Some(authority) = &self.shape_authority {
            if authority.len() != ports.len() {
                return Err(Error::PortCoverage);
            }
            let mut seen = BTreeSet::new();
            for (port, data) in authority {
                if !seen.insert(*port) {
                    return Err(Error::DuplicatePort);
                }
                let p = ports
                    .iter()
                    .find(|p| p.port == *port)
                    .ok_or(Error::PortCoverage)?;
                let d = self
                    .data_nodes
                    .iter()
                    .find(|d| d.node == *data)
                    .ok_or(Error::PortCoverage)?;
                if p.shape != d.shape || p.valid_shape != d.valid_shape {
                    return Err(Error::InvalidShape);
                }
            }
        }
        let mut bytes = if self.shape_authority.is_some() {
            b"zkie-numeric-proofdag-spec-v6-datanode-shape".to_vec()
        } else {
            b"zkie-numeric-proofdag-spec-v5-tensor-range".to_vec()
        };
        for v in [
            &self.approved_graph,
            &self.model,
            &self.relation_versions,
            &self.static_commitments,
            &self.rules,
        ] {
            frame(&mut bytes, v);
        }
        frame(&mut bytes, self.node_configs.canonical_bytes());
        let mut data: Vec<_> = self.data_nodes.iter().collect();
        data.sort_by_key(|d| d.node);
        if data.is_empty() || data.windows(2).any(|pair| pair[0].node == pair[1].node) {
            return Err(Error::Empty);
        }
        bytes.extend((data.len() as u64).to_le_bytes());
        for value in data {
            value.append(&mut bytes);
        }
        bytes.extend((ports.len() as u64).to_le_bytes());
        for p in ports {
            if let Some(authority) = &self.shape_authority {
                let (_, data) = authority
                    .iter()
                    .find(|(port, _)| *port == p.port)
                    .ok_or(Error::PortCoverage)?;
                bytes.extend(data.to_le_bytes());
                p.append(&mut bytes, false);
            } else {
                p.append(&mut bytes, true);
            }
        }
        Ok(ProofDagId(Sha256::digest(bytes).into()))
    }
}

/// Conservative integer interval analysis. Inputs must already have separately
/// authenticated bounds; the result alone is not a runtime constraint.
pub fn checked_mul_bounds(
    a: (i128, i128),
    b: (i128, i128),
    terms: u64,
) -> Result<(i128, i128), Error> {
    if a.0 > a.1 || b.0 > b.1 || terms == 0 {
        return Err(Error::InvalidRange);
    }
    let values = [
        a.0.checked_mul(b.0),
        a.0.checked_mul(b.1),
        a.1.checked_mul(b.0),
        a.1.checked_mul(b.1),
    ];
    let vals: Vec<i128> = values
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .ok_or(Error::InvalidRange)?;
    let lo = vals
        .iter()
        .min()
        .unwrap()
        .checked_mul(i128::from(terms))
        .ok_or(Error::InvalidRange)?;
    let hi = vals
        .iter()
        .max()
        .unwrap()
        .checked_mul(i128::from(terms))
        .ok_or(Error::InvalidRange)?;
    if lo < -CENTERED_MAX || hi > CENTERED_MAX {
        return Err(Error::InvalidRange);
    }
    Ok((lo, hi))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn port() -> NumericPort {
        NumericPort {
            node: 1,
            port: 0,
            shape: vec![256],
            valid_shape: vec![256],
            encoding: "mle-little-endian".into(),
            min: -100,
            max: 100,
            total_bits: 16,
            fraction_bits: 8,
            zero_point: 0,
            rounding: Rounding::NearestTiesEven,
            conversion: Conversion::Requantize { divisor: 2 },
            budget: ErrorBudget {
                reference: "native".into(),
                metric: "absolute".into(),
                aggregation: "item".into(),
                domain: "finite".into(),
                numerator: 1,
                denominator: 1000,
                worst_case: true,
            },
            evidence: "input contract".into(),
        }
    }
    fn spec() -> CompiledSpec {
        CompiledSpec {
            shape_authority: None,
            data_nodes: vec![DataSpec {
                node: 0,
                source: DataSource::Dynamic,
                shape: vec![256],
                valid_shape: vec![256],
                encoding: "mle-little-endian".into(),
                total_bits: 16,
                fraction_bits: 8,
                zero_point: 0,
                min: -100,
                max: 100,
                rounding: Rounding::Exact,
            }],
            approved_graph: vec![1],
            model: vec![2],
            relation_versions: vec![9],
            static_commitments: vec![3],
            rules: vec![4],
            node_configs: crate::node::config::FrozenNodeConfigs::compile(vec![
                crate::node::config::NodeConfig {
                    instance: 1,
                    relation: "fixture".into(),
                    parameters: vec![(
                        "output".into(),
                        crate::node::config::Parameter::Unsigned(1),
                    )],
                },
            ])
            .unwrap(),
            ports: vec![port()],
        }
    }
    #[test]
    fn identity_binds_numeric_metadata_and_other_components() {
        let s = spec();
        let id = s.id().unwrap();
        let mut t = s.clone();
        t.ports[0].fraction_bits += 1;
        assert_ne!(id, t.id().unwrap());
        let mut t = s.clone();
        t.ports[0].budget.numerator += 1;
        assert_ne!(id, t.id().unwrap());
        let mut t = s.clone();
        t.static_commitments.push(4);
        assert_ne!(id, t.id().unwrap());
        let mut t = s.clone();
        t.ports.push(port());
        assert_eq!(t.id(), Err(Error::DuplicatePort));
        let mut t = s.clone();
        t.ports[0].budget.denominator = 0;
        assert_eq!(t.id(), Err(Error::InvalidBudget));
        let mut t = s.clone();
        t.ports[0].min = -32769;
        assert_eq!(t.id(), Err(Error::InvalidRange));
    }
    #[test]
    fn wide_signed_port_still_enforces_centered_field_limit() {
        let mut p = port();
        p.total_bits = 64;
        p.fraction_bits = 51;
        p.min = -6_576_731_853_854_605_312;
        p.max = 6_576_731_853_854_605_312;
        p.conversion = Conversion::Identity;
        assert!(p.validate().is_ok());
        p.max = i64::MAX;
        assert_eq!(p.validate(), Err(Error::InvalidRange));
        p.max = 1;
        p.total_bits = 65;
        assert_eq!(p.validate(), Err(Error::InvalidPrecision));
    }
    #[test]
    fn accumulator_bounds_reject_field_wrap_and_host_overflow() {
        assert_eq!(checked_mul_bounds((-3, 4), (-5, 2), 3), Ok((-60, 45)));
        assert_eq!(
            checked_mul_bounds((CENTERED_MAX, CENTERED_MAX), (2, 2), 1),
            Err(Error::InvalidRange)
        );
        assert_eq!(
            checked_mul_bounds((i128::MIN, i128::MIN), (-1, -1), 1),
            Err(Error::InvalidRange)
        );
    }
}
