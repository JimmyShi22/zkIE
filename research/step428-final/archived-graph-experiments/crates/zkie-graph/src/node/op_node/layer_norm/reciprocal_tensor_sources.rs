//! Verifier-owned semantic source mapping for reciprocal tensor relation plans.
//! Mapping sources does not authenticate them or prove their numeric ranges.
use super::{
    reciprocal_tensor_plan::{FeatureInputs, TensorPlan},
    reciprocal_tensor_witness::TensorWitness,
};
use crate::plan::execution::Slot;
use std::collections::HashMap;
use zkie_core::{pcs::whir::Scalar, protocols::range};
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Source {
    Input(usize),
    Normalized(usize),
    Remainder(usize, usize),
    Mean,
    Reciprocal,
    MeanRemainder,
    Statistic(usize),
    RowTerminal(usize),
    MeanRhs(usize),
    MeanCarry(usize),
    Middle(usize, usize),
    Gamma(usize),
    Beta(usize),
}
pub(crate) fn is_virtual(p: &TensorPlan, source: Source) -> bool {
    matches!(
        source,
        Source::Input(_) | Source::Normalized(_) | Source::Remainder(_, _)
    ) || (p.statistics.virtualized && matches!(source, Source::Statistic(_)))
}
impl Source {
    pub(crate) fn bytes(self) -> [u8; 17] {
        let (tag, a, b) = match self {
            Self::Input(a) => (0, a, 0),
            Self::Normalized(a) => (1, a, 0),
            Self::Remainder(a, b) => (2, a, b),
            Self::Mean => (3, 0, 0),
            Self::Reciprocal => (4, 0, 0),
            Self::MeanRemainder => (5, 0, 0),
            Self::Statistic(a) => (6, a, 0),
            Self::RowTerminal(a) => (7, a, 0),
            Self::MeanRhs(a) => (8, a, 0),
            Self::MeanCarry(a) => (9, a, 0),
            Self::Middle(a, b) => (10, a, b),
            Self::Gamma(a) => (11, a, 0),
            Self::Beta(a) => (12, a, 0),
        };
        let mut out = [0; 17];
        out[0] = tag;
        out[1..9].copy_from_slice(&(a as u64).to_le_bytes());
        out[9..].copy_from_slice(&(b as u64).to_le_bytes());
        out
    }
}
pub struct Layout {
    pub row: HashMap<Slot, Source>,
    pub statistics: HashMap<Slot, Source>,
    pub mean: HashMap<Slot, Source>,
    pub product: HashMap<Slot, Source>,
    pub affine: HashMap<Slot, Source>,
}
fn insert(m: &mut HashMap<Slot, Source>, s: Slot, v: Source) -> Result<(), &'static str> {
    if m.insert(s, v).is_some() {
        return Err("duplicate reciprocal tensor terminal");
    }
    Ok(())
}
fn feature(
    m: &mut HashMap<Slot, Source>,
    f: &FeatureInputs,
    produced: bool,
) -> Result<(), &'static str> {
    if !produced {
        for (k, &s) in f.normalized.iter().enumerate() {
            insert(m, s, Source::Normalized(k))?;
        }
    }
    for (r, limb) in f.remainders.iter().enumerate() {
        if produced {
            continue;
        }
        if limb.len() != f.normalized.len() {
            return Err("reciprocal source chunks");
        }
        if r == 1 && f.middle.is_some() {
            continue;
        }
        for (k, &s) in limb.iter().enumerate() {
            insert(m, s, Source::Remainder(r, k))?;
        }
    }
    if let Some(middle) = &f.middle {
        for (j, group) in middle.iter().enumerate() {
            for (k, &s) in group.iter().enumerate() {
                insert(m, s, Source::Middle(j, k))?;
            }
        }
    }
    Ok(())
}
impl Layout {
    pub fn new(p: &TensorPlan) -> Result<Self, &'static str> {
        let mut row = HashMap::new();
        for (i, t) in p.row.terminals.iter().enumerate() {
            let src = if t.slot == p.row.reciprocal {
                Source::Reciprocal
            } else if t.slot == p.row.mean_remainder {
                Source::MeanRemainder
            } else if let Some(j) = p.row.statistics.iter().position(|&s| s == t.slot) {
                Source::Statistic(j)
            } else {
                Source::RowTerminal(i)
            };
            insert(&mut row, t.slot, src)?;
        }
        let mut statistics = HashMap::new();
        feature(&mut statistics, &p.statistics.feature, false)?;
        if !p.statistics.virtualized {
            for (i, &s) in p.statistics.statistics.iter().enumerate() {
                insert(&mut statistics, s, Source::Statistic(i))?;
            }
        }
        let mut mean = HashMap::new();
        feature(&mut mean, &p.mean.feature, false)?;
        insert(&mut mean, p.mean.reciprocal, Source::Reciprocal)?;
        insert(&mut mean, p.mean.mean_remainder, Source::MeanRemainder)?;
        for (i, &s) in p.mean.rhs.iter().enumerate() {
            insert(&mut mean, s, Source::MeanRhs(i))?;
        }
        for (i, &s) in p.mean.carries.iter().enumerate() {
            insert(&mut mean, s, Source::MeanCarry(i))?;
        }
        let mut product = HashMap::new();
        feature(&mut product, &p.product.feature, true)?;
        for (i, &s) in p.product.input.iter().enumerate() {
            insert(&mut product, s, Source::Input(i))?;
        }
        insert(&mut product, p.product.mean, Source::Mean)?;
        insert(&mut product, p.product.reciprocal, Source::Reciprocal)?;
        let mut affine = HashMap::new();
        for (i, &s) in p.affine.normalized.iter().enumerate() {
            insert(&mut affine, s, Source::Normalized(i))?;
        }
        for (i, &s) in p.affine.gamma.iter().enumerate() {
            insert(&mut affine, s, Source::Gamma(i))?;
        }
        for (i, &s) in p.affine.beta.iter().enumerate() {
            insert(&mut affine, s, Source::Beta(i))?;
        }
        Ok(Self {
            row,
            statistics,
            mean,
            product,
            affine,
        })
    }
    /// Distinct semantic sources in a deterministic order.
    pub fn all_sources(&self) -> Vec<Source> {
        let mut sources: Vec<_> = [
            &self.row,
            &self.statistics,
            &self.mean,
            &self.product,
            &self.affine,
        ]
        .iter()
        .flat_map(|m| m.values().copied())
        .collect();
        sources.sort_by_key(|s| s.bytes());
        sources.dedup();
        sources
    }
    /// Canonical verifier-owned slot-to-source binding, including stage order.
    pub fn canonical(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for m in [
            &self.row,
            &self.statistics,
            &self.mean,
            &self.product,
            &self.affine,
        ] {
            let mut entries: Vec<_> = m.iter().map(|(&s, &v)| (s.0, v)).collect();
            entries.sort_by_key(|x| x.0);
            out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
            for (s, v) in entries {
                out.extend_from_slice(&(s as u64).to_le_bytes());
                out.extend_from_slice(&v.bytes());
            }
        }
        out
    }
}
fn field(v: &[i64]) -> Vec<Scalar> {
    v.iter().copied().map(range::signed).collect()
}
fn packed(
    v: &[i64],
    tokens: usize,
    features: usize,
    k: usize,
    width: usize,
) -> Result<Vec<Scalar>, &'static str> {
    if v.len()
        != tokens
            .checked_mul(features)
            .ok_or("reciprocal source shape")?
        || k >= features / width
    {
        return Err("reciprocal source shape");
    }
    Ok((0..tokens)
        .flat_map(|r| {
            v[r * features + k * width..r * features + (k + 1) * width]
                .iter()
                .copied()
                .map(range::signed)
        })
        .collect())
}
/// Host values for a mapped source. The caller must authenticate and range-check them.
pub fn values(
    p: &TensorPlan,
    w: &TensorWitness,
    x: &[i64],
    gamma: &[i64],
    beta: &[i64],
    src: Source,
) -> Result<Vec<Scalar>, &'static str> {
    let tokens = 1usize << p.token_bits;
    let width = 1usize << p.feature_bits;
    let features = p.affine.normalized.len() * width;
    let row = |v: &[i64]| {
        if v.len() == tokens {
            Ok(field(v))
        } else {
            Err("reciprocal native row shape")
        }
    };
    match src {
        Source::Input(k) => packed(x, tokens, features, k, width),
        Source::Normalized(k) => packed(&w.normalized, tokens, features, k, width),
        Source::Remainder(r, k) => packed(
            w.remainder_limbs.get(r).ok_or("reciprocal limb")?,
            tokens,
            features,
            k,
            width,
        ),
        Source::Mean => row(&w.mean),
        Source::Reciprocal => row(&w.reciprocal),
        Source::MeanRemainder => row(&w.mean_remainder),
        Source::Statistic(i) => {
            let slot = *p.row.statistics.get(i).ok_or("reciprocal statistic")?;
            let n = p
                .row
                .terminals
                .iter()
                .position(|t| t.slot == slot)
                .ok_or("reciprocal statistic source")?;
            row(w.row_terminals.get(n).ok_or("reciprocal row")?)
        }
        Source::RowTerminal(i) => row(w.row_terminals.get(i).ok_or("reciprocal row")?),
        Source::MeanRhs(i) => row(w.mean_rhs.get(i).ok_or("reciprocal mean rhs")?),
        Source::MeanCarry(i) => row(w.mean_carries.get(i).ok_or("reciprocal mean carry")?),
        Source::Middle(j, k) => packed(
            w.split_fragments
                .as_ref()
                .ok_or("reciprocal middle")?
                .get(j)
                .ok_or("reciprocal middle")?,
            tokens,
            features,
            k,
            width,
        ),
        Source::Gamma(k) | Source::Beta(k) => {
            let v = if matches!(src, Source::Gamma(_)) {
                gamma
            } else {
                beta
            };
            if v.len() != features || k >= features / width {
                return Err("reciprocal static shape");
            }
            Ok(field(&v[k * width..(k + 1) * width]))
        }
    }
}

/// Required commitment domain and range obligation for a semantic source.
/// `range=None` means the row digit relations must establish the range instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spec {
    pub variables: usize,
    pub is_static: bool,
    pub range: Option<(i64, u8)>,
}
fn configured_range(min: i64, max: i64) -> Result<(i64, u8), &'static str> {
    let size = i128::from(max) - i128::from(min) + 1;
    if size <= 1 || !((size as u128).is_power_of_two()) {
        return Err("reciprocal source configured range");
    }
    let bits = (size as u128).trailing_zeros() as u8;
    zkie_core::protocols::range::checked_bounds(min, bits)?;
    Ok((min, bits))
}
/// Configuration-derived obligations; the caller must actually establish them.
/// In the direct strategy the product plan proves the constant-floor
/// relation, including its remainder range, and proves equality between that
/// remainder and this source. The enclosing proof must verify every product root.
pub(crate) fn direct_floor_implies_remainder(
    p: &TensorPlan,
    instance: &super::reciprocal_instance::Frozen,
    source: Source,
) -> bool {
    let Source::Remainder(0, k) = source else {
        return false;
    };
    let super::reciprocal_strategy::Strategy::Direct(cfg) = instance.strategy() else {
        return false;
    };
    cfg.validate().is_ok()
        && cfg.shift <= instance.config().limb_bits
        && p.product.feature.middle.is_none()
        && p.product
            .feature
            .remainders
            .first()
            .is_some_and(|v| k < v.len())
        && p.product.roots.is_empty()
}
pub fn specification(
    p: &TensorPlan,
    instance: &super::reciprocal_instance::Frozen,
    source: Source,
) -> Result<Spec, &'static str> {
    use super::reciprocal_row_plan::Range;
    let c = instance.config();
    let profile = instance.profile()?;
    let row = usize::from(p.token_bits);
    let tensor = row + usize::from(p.feature_bits);
    let feat = usize::from(p.feature_bits);
    let chunks = p.affine.normalized.len();
    let signed = |b: u8| -> Result<(i64, u8), &'static str> {
        if !(2..=62).contains(&b) {
            return Err("reciprocal source signed width");
        }
        Ok((-(1i64 << (b - 1)), b))
    };
    let chunk = |k: usize| {
        if k < chunks {
            Ok(())
        } else {
            Err("reciprocal source chunk")
        }
    };
    let (variables, is_static, range) = match source {
        Source::Input(k) => {
            chunk(k)?;
            (
                tensor,
                false,
                Some(configured_range(c.ports.x.min, c.ports.x.max)?),
            )
        }
        Source::Normalized(k) => {
            chunk(k)?;
            (tensor, false, Some(signed(c.normalized_total_bits)?))
        }
        Source::Remainder(r, k) => {
            chunk(k)?;
            if r >= profile.remainder_limbs {
                return Err("reciprocal source limb");
            }
            let used = r
                .checked_mul(usize::from(c.limb_bits))
                .ok_or("reciprocal source limb")?;
            let bits =
                (usize::from(profile.product_shift) - used).min(usize::from(c.limb_bits)) as u8;
            let range = if direct_floor_implies_remainder(p, instance, source) {
                None
            } else {
                Some((0, bits))
            };
            (tensor, false, range)
        }
        Source::Mean => (
            row,
            false,
            Some(configured_range(c.ports.a.min, c.ports.a.max)?),
        ),
        Source::Reciprocal => (row, false, Some((0, profile.reciprocal_bits))),
        Source::MeanRemainder => {
            let bits = (usize::BITS - (c.features - 1).leading_zeros()) as u8;
            (row, false, Some((0, bits)))
        }
        Source::Statistic(i) => {
            if i >= p.row.statistics.len() {
                return Err("reciprocal statistic source");
            }
            (row, false, None)
        }
        Source::RowTerminal(i) => {
            let t = p.row.terminals.get(i).ok_or("reciprocal row source")?;
            let r = match t.range {
                Range::Unsigned(b) => Some((0, b)),
                Range::Signed(b) => Some(signed(b)?),
                Range::ImpliedByDigits => None,
            };
            (row, false, r)
        }
        Source::MeanRhs(i) => {
            if i >= p.mean.rhs.len() {
                return Err("reciprocal mean rhs source");
            }
            (row, false, Some((0, c.limb_bits)))
        }
        Source::MeanCarry(i) => {
            if i >= p.mean.carries.len() {
                return Err("reciprocal mean carry source");
            }
            (row, false, Some(signed(30)?))
        }
        Source::Middle(j, k) => {
            chunk(k)?;
            let split = match instance.strategy() {
                super::reciprocal_strategy::Strategy::Split(x) => x.split_bits,
                _ => return Err("reciprocal middle source"),
            };
            if j > 1 || split <= c.limb_bits || split >= 2 * c.limb_bits {
                return Err("reciprocal middle source");
            }
            (
                tensor,
                false,
                Some((
                    0,
                    if j == 0 {
                        split - c.limb_bits
                    } else {
                        2 * c.limb_bits - split
                    },
                )),
            )
        }
        Source::Gamma(k) => {
            chunk(k)?;
            (
                feat,
                true,
                Some(configured_range(c.ports.gamma.min, c.ports.gamma.max)?),
            )
        }
        Source::Beta(k) => {
            chunk(k)?;
            (
                feat,
                true,
                Some(configured_range(c.ports.beta.min, c.ports.beta.max)?),
            )
        }
    };
    if let Some((min, bits)) = range {
        zkie_core::protocols::range::checked_bounds(min, bits)?;
    }
    Ok(Spec {
        variables,
        is_static,
        range,
    })
}

/// Values committed in the PCS domain. If the row domain is smaller than the
/// PCS minimum, the extra rows are a fully constrained zero-input row witness.
pub fn commitment_values(
    p: &TensorPlan,
    instance: &super::reciprocal_instance::Frozen,
    w: &TensorWitness,
    x: &[i64],
    gamma: &[i64],
    beta: &[i64],
    source: Source,
) -> Result<Vec<Scalar>, &'static str> {
    let spec = specification(p, instance, source)?;
    let mut out = values(p, w, x, gamma, beta, source)?;
    let vars = spec
        .variables
        .max(zkie_core::pcs::whir::Backend::minimum_num_variables());
    if out.len() != 1usize << spec.variables {
        return Err("reciprocal source PCS shape");
    }
    if out.len() < (1usize << vars) {
        let index = match source {
            Source::Reciprocal => p
                .row
                .terminals
                .iter()
                .position(|t| t.slot == p.row.reciprocal),
            Source::MeanRemainder => p
                .row
                .terminals
                .iter()
                .position(|t| t.slot == p.row.mean_remainder),
            Source::Statistic(i) => p
                .row
                .statistics
                .get(i)
                .and_then(|s| p.row.terminals.iter().position(|t| t.slot == *s)),
            Source::RowTerminal(i) => Some(i),
            _ => None,
        };
        let fill = if let Some(i) = index {
            let padding = w
                .pcs_padding_row
                .as_ref()
                .ok_or("reciprocal PCS padding witness")?;
            range::signed(*padding.get(i).ok_or("reciprocal PCS padding witness")?)
        } else {
            Scalar::new(0)
        };
        out.resize(1usize << vars, fill);
    }
    Ok(out)
}
