//! EXP-table building block for causal Softmax; this is not a complete node.
//! The caller must bind the input/output roots, authenticated table, tensor
//! layout, causal mask, C selection, and all outstanding graph claims.
use super::{rne_score as rne, EXP_CLIP_MAGNITUDE, PROBABILITY_FRACTION_BITS, SCORE_FRACTION_BITS};
use crate::node::data_node::GraphBoundary;
use zkie_core::pcs::whir::{Backend, Commitment, ProverData, Scalar};
use zkie_core::protocols::{
    arithmetic::{affine, bounded_max},
    lookup::logup_tensor as lookup,
    range, tensor_projection as projection,
};

#[derive(serde::Serialize, serde::Deserialize)]
pub struct LookupProof {
    rounded: rne::Roots,
    rounded_proof: rne::Proof,
    clamped: bounded_max::Roots,
    clamped_proof: bounded_max::Proof,
    offset_proof: affine::Proof,
    zero_proof: affine::Proof,
    index_low: range::Proof,
    index_high: range::Proof,
    lookup_roots: lookup::Roots,
    lookup_proof: lookup::Proof,
    value_root: Commitment,
    index_link: projection::Proof,
    value_link: projection::Proof,
}
impl LookupProof {
    pub fn input_root(&self) -> Option<&Commitment> {
        self.rounded.columns.get(rne::INPUT)
    }
    pub fn output_root(&self) -> &Commitment {
        &self.value_root
    }
    pub fn table_root(&self) -> &Commitment {
        &self.lookup_roots.table
    }
}
pub struct LookupWitness {
    /// Reusable committed input and output witnesses for graph composition.
    pub input: ProverData,
    pub output: ProverData,
}
fn checked(bits: u8, small: &Backend, wide: &Backend) -> Result<(usize, usize, i64), &'static str> {
    if !matches!(bits, 10 | 12 | 14) {
        return Err("softmax exp bits");
    }
    let n = 1usize
        .checked_shl(small.num_variables() as u32)
        .ok_or("softmax tensor shape")?;
    let cutoff = usize::from(EXP_CLIP_MAGNITUDE)
        .checked_shl(bits.into())
        .ok_or("softmax table shape")?;
    let minimum = n.max((cutoff + 1).next_power_of_two());
    let wide_len = 1usize
        .checked_shl(wide.num_variables() as u32)
        .ok_or("softmax lookup backend")?;
    if wide_len < minimum {
        return Err("softmax lookup backend");
    }
    Ok((n, wide_len, cutoff as i64))
}
fn offset_statement(r: &rne::Roots, m: &bounded_max::Roots, cutoff: i64) -> affine::Statement {
    affine::Statement {
        roots: vec![
            m.columns[bounded_max::LEFT].clone(),
            r.columns[rne::ROUNDED].clone(),
        ],
        coefficients: vec![Scalar::new(1), Scalar::new(0) - Scalar::new(1)],
        constant: Scalar::new(0) - Scalar::new(cutoff as u64),
    }
}
fn zero_statement(m: &bounded_max::Roots) -> affine::Statement {
    affine::Statement {
        roots: vec![m.columns[bounded_max::RIGHT].clone()],
        coefficients: vec![Scalar::new(1)],
        constant: Scalar::new(0),
    }
}
/// Produce a table lookup for every delta, including zero-tail clamping.
/// Table authentication and the source relation are the caller's obligations.
pub fn prove_lookup(
    small: &Backend,
    wide: &Backend,
    bits: u8,
    delta: &[i64],
    table: &[i64],
    binding: &[u8],
) -> Result<(Vec<i64>, LookupProof, LookupWitness), &'static str> {
    let (_, wide_len, _) = checked(bits, small, wide)?;
    if table.len() > wide_len {
        return Err("softmax table shape");
    }
    let mut padded: Vec<Scalar> = table.iter().map(|&v| range::signed(v)).collect();
    padded.resize(wide_len, Scalar::new(0));
    let (root, data) = wide
        .commit(&padded, &mut wide.context())
        .map_err(|_| "softmax table commit")?;
    prove_lookup_reusing_table(small, wide, bits, delta, table, &root, &data, binding)
}

#[allow(clippy::too_many_arguments)]
pub fn prove_lookup_reusing_table(
    small: &Backend,
    wide: &Backend,
    bits: u8,
    delta: &[i64],
    table: &[i64],
    table_root: &Commitment,
    table_data: &ProverData,
    binding: &[u8],
) -> Result<(Vec<i64>, LookupProof, LookupWitness), &'static str> {
    let (n, wide_len, cutoff) = checked(bits, small, wide)?;
    if binding.is_empty()
        || delta.len() != n
        || table.len() != cutoff as usize + 1
        || table[0] != 0
        || table
            .iter()
            .any(|&v| !(0..=(1 << PROBABILITY_FRACTION_BITS)).contains(&v))
    {
        return Err("softmax lookup input");
    }
    let rw = rne::compute(delta, SCORE_FRACTION_BITS - bits)?;
    let (rr, rd) = rne::commit_witness(small, &rw)?;
    let rp = rne::prove(
        &GraphBoundary,
        small,
        &rr,
        &rd,
        &rw,
        SCORE_FRACTION_BITS - bits,
    )?;
    let shifted: Vec<i64> = rw.columns[rne::ROUNDED]
        .iter()
        .map(|&v| v + cutoff)
        .collect();
    let max_config = bounded_max::Config { bits: bits + 11 };
    let mw = bounded_max::compute(&shifted, &vec![0; n], max_config)?;
    let (mr, md) = bounded_max::commit(small, &mw)?;
    let mp = bounded_max::prove(&GraphBoundary, small, max_config, &mr, &md, &mw)?;
    let offset = offset_statement(&rr, &mr, cutoff);
    let cp = affine::prove(
        &GraphBoundary,
        affine::Version::Variables(small.num_variables()),
        small,
        &offset,
        &[
            md.columns[bounded_max::LEFT].clone(),
            rd.columns[rne::ROUNDED].clone(),
        ],
    )?;
    let zp = affine::prove(
        &GraphBoundary,
        affine::Version::Variables(small.num_variables()),
        small,
        &zero_statement(&mr),
        &[md.columns[bounded_max::RIGHT].clone()],
    )?;
    let index_i64 = &mw.columns[bounded_max::OUTPUT];
    let indices: Vec<usize> = index_i64.iter().map(|&v| v as usize).collect();
    if indices.iter().any(|&v| v >= table.len()) {
        return Err("softmax lookup index");
    }
    let output: Vec<i64> = indices.iter().map(|&i| table[i]).collect();
    let small_value: Vec<Scalar> = output.iter().map(|&v| Scalar::new(v as u64)).collect();
    let (value_root, value_data) = small
        .commit(&small_value, &mut small.context())
        .map_err(|_| "softmax output commit")?;
    let low = range::prove(
        &GraphBoundary,
        small,
        &mr.columns[bounded_max::OUTPUT],
        md.columns[bounded_max::OUTPUT].clone(),
        index_i64,
        0,
        bits + 5,
    )?;
    let high = range::prove(
        &GraphBoundary,
        small,
        &mr.columns[bounded_max::OUTPUT],
        md.columns[bounded_max::OUTPUT].clone(),
        index_i64,
        -(cutoff - 1),
        bits + 5,
    )?;
    let mut big_indices = indices;
    big_indices.resize(wide_len, 0);
    let big_index: Vec<Scalar> = big_indices.iter().map(|&v| Scalar::new(v as u64)).collect();
    let mut big_value = small_value;
    big_value.resize(wide_len, Scalar::new(0));
    let mut big_table: Vec<Scalar> = table.iter().map(|&v| Scalar::new(v as u64)).collect();
    big_table.resize(wide_len, Scalar::new(0));
    let (ir, id) = wide
        .commit(&big_index, &mut wide.context())
        .map_err(|_| "softmax index commit")?;
    let (vr, vd) = wide
        .commit(&big_value, &mut wide.context())
        .map_err(|_| "softmax value commit")?;
    let tr = table_root.clone();
    let td = table_data.clone();
    let roots = lookup::Roots {
        index: ir,
        value: vr,
        table: tr,
    };
    let data = lookup::Data {
        index: id,
        value: vd,
        table: td,
    };
    let lp = lookup::prove(
        &GraphBoundary,
        wide,
        &roots,
        &data,
        &big_indices,
        &big_value,
        &big_table,
    )?;
    let il = projection::prove(
        &GraphBoundary,
        small,
        wide,
        &roots.index,
        &mr.columns[bounded_max::OUTPUT],
        &data.index,
        &md.columns[bounded_max::OUTPUT],
        0,
        binding,
    )?;
    let vl = projection::prove(
        &GraphBoundary,
        small,
        wide,
        &roots.value,
        &value_root,
        &data.value,
        &value_data,
        0,
        binding,
    )?;
    let witness = LookupWitness {
        input: rd.columns[rne::INPUT].clone(),
        output: value_data,
    };
    Ok((
        output,
        LookupProof {
            rounded: rr,
            rounded_proof: rp,
            clamped: mr,
            clamped_proof: mp,
            offset_proof: cp,
            zero_proof: zp,
            index_low: low,
            index_high: high,
            lookup_roots: roots,
            lookup_proof: lp,
            value_root,
            index_link: il,
            value_link: vl,
        },
        witness,
    ))
}
/// Checks only this component. A successful return does not close graph claims.
pub fn verify_lookup(
    small: &Backend,
    wide: &Backend,
    bits: u8,
    expected_table: &Commitment,
    binding: &[u8],
    p: &LookupProof,
) -> Result<(), &'static str> {
    let (_, _, cutoff) = checked(bits, small, wide)?;
    if binding.is_empty() || &p.lookup_roots.table != expected_table {
        return Err("softmax table binding");
    }
    rne::verify(
        &GraphBoundary,
        small,
        &p.rounded,
        SCORE_FRACTION_BITS - bits,
        &p.rounded_proof,
    )?;
    bounded_max::verify(
        &GraphBoundary,
        small,
        bounded_max::Config { bits: bits + 11 },
        &p.clamped,
        &p.clamped_proof,
    )?;
    affine::verify(
        &GraphBoundary,
        affine::Version::Variables(small.num_variables()),
        small,
        &offset_statement(&p.rounded, &p.clamped, cutoff),
        &p.offset_proof,
    )?;
    affine::verify(
        &GraphBoundary,
        affine::Version::Variables(small.num_variables()),
        small,
        &zero_statement(&p.clamped),
        &p.zero_proof,
    )?;
    range::verify(
        &GraphBoundary,
        small,
        &p.clamped.columns[bounded_max::OUTPUT],
        0,
        bits + 5,
        &p.index_low,
    )?;
    range::verify(
        &GraphBoundary,
        small,
        &p.clamped.columns[bounded_max::OUTPUT],
        -(cutoff - 1),
        bits + 5,
        &p.index_high,
    )?;
    lookup::verify(&GraphBoundary, wide, &p.lookup_roots, &p.lookup_proof)?;
    projection::verify(
        &GraphBoundary,
        small,
        wide,
        &p.lookup_roots.index,
        &p.clamped.columns[bounded_max::OUTPUT],
        0,
        binding,
        &p.index_link,
    )?;
    projection::verify(
        &GraphBoundary,
        small,
        wide,
        &p.lookup_roots.value,
        &p.value_root,
        0,
        binding,
        &p.value_link,
    )
}
#[cfg(feature = "research-test-hooks")]
impl LookupProof {
    pub fn research_wrong_lookup_value(&mut self) {
        self.lookup_proof.research_shift_query_value(Scalar::new(1));
    }
}
#[cfg(feature = "research-test-hooks")]
impl LookupProof {
    pub fn research_wrong_tail_binding(&mut self) {
        if self.clamped.columns.len() > bounded_max::OUTPUT {
            self.clamped
                .columns
                .swap(bounded_max::LEFT, bounded_max::OUTPUT);
        }
    }
}
