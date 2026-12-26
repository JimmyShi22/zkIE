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
impl Source {
    fn bytes(self) -> [u8; 17] {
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
fn feature(m: &mut HashMap<Slot, Source>, f: &FeatureInputs) -> Result<(), &'static str> {
    for (k, &s) in f.normalized.iter().enumerate() {
        insert(m, s, Source::Normalized(k))?;
    }
    for (r, limb) in f.remainders.iter().enumerate() {
        if limb.len() != f.normalized.len() {
            return Err("reciprocal source chunks");
        }
        for (k, &s) in limb.iter().enumerate() {
            insert(m, s, Source::Remainder(r, k))?;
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
        feature(&mut statistics, &p.statistics.feature)?;
        for (i, &s) in p.statistics.statistics.iter().enumerate() {
            insert(&mut statistics, s, Source::Statistic(i))?;
        }
        let mut mean = HashMap::new();
        feature(&mut mean, &p.mean.feature)?;
        insert(&mut mean, p.mean.reciprocal, Source::Reciprocal)?;
        insert(&mut mean, p.mean.mean_remainder, Source::MeanRemainder)?;
        for (i, &s) in p.mean.rhs.iter().enumerate() {
            insert(&mut mean, s, Source::MeanRhs(i))?;
        }
        for (i, &s) in p.mean.carries.iter().enumerate() {
            insert(&mut mean, s, Source::MeanCarry(i))?;
        }
        let mut product = HashMap::new();
        feature(&mut product, &p.product.feature)?;
        for (i, &s) in p.product.input.iter().enumerate() {
            insert(&mut product, s, Source::Input(i))?;
        }
        insert(&mut product, p.product.mean, Source::Mean)?;
        insert(&mut product, p.product.reciprocal, Source::Reciprocal)?;
        if let Some(m) = &p.product.middle {
            for (j, group) in m.iter().enumerate() {
                for (i, &s) in group.iter().enumerate() {
                    insert(&mut product, s, Source::Middle(j, i))?;
                }
            }
        }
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
