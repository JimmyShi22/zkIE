//! EXP-table building block for causal Softmax; this is not a complete node.
//! The caller must bind the input/output roots, authenticated table, tensor
//! layout, causal mask, C selection, and all outstanding graph claims.
use super::{
    requantize as rescale, EXP_CLIP_MAGNITUDE, PROBABILITY_FRACTION_BITS, SCORE_FRACTION_BITS,
};
use crate::node::data_node::GraphBoundary;
use zkie_core::pcs::whir::{Backend, Commitment, ProverData, Scalar};
use zkie_core::protocols::{
    arithmetic::{affine, bounded_max},
    lookup::logup_indexed as lookup,
    range,
};

#[derive(serde::Serialize, serde::Deserialize)]
pub struct LookupProof {
    rounded: rescale::Roots,
    rounded_proof: rescale::Proof,
    clamped: bounded_max::PublicConstantRoots,
    clamped_proof: bounded_max::PublicConstantProof,
    offset_proof: affine::Proof,
    index_low: range::Proof,
    index_high: range::Proof,
    lookup_roots: lookup::Roots,
    lookup_proof: lookup::HeterogeneousProof,
    value_root: Commitment,
}
impl LookupProof {
    pub fn input_root(&self) -> Option<&Commitment> {
        Some(&self.rounded.numerator)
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
    let minimum = (cutoff + 1).next_power_of_two();
    let wide_len = 1usize
        .checked_shl(wide.num_variables() as u32)
        .ok_or("softmax lookup backend")?;
    if wide_len != minimum {
        return Err("softmax lookup backend");
    }
    Ok((n, wide_len, cutoff as i64))
}
fn offset_statement(
    r: &rescale::Roots,
    m: &bounded_max::PublicConstantRoots,
    cutoff: i64,
) -> Result<affine::Statement, &'static str> {
    Ok(affine::Statement {
        roots: vec![m.column(bounded_max::LEFT)?.clone(), r.quotient.clone()],
        coefficients: vec![Scalar::new(1), Scalar::new(0) - Scalar::new(1)],
        constant: Scalar::new(0) - Scalar::new(cutoff as u64),
    })
}
/// Produce a table lookup for every delta, including zero-tail clamping.
/// Table authentication and the source relation are the caller's obligations.
pub fn prove_lookup(
    small: &Backend,
    wide: &Backend,
    bits: u8,
    rounding: zkie_core::protocols::division::constant_floor::Rounding,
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
    prove_lookup_reusing_table(
        small, wide, bits, rounding, delta, table, &root, &data, binding,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn prove_lookup_reusing_table(
    small: &Backend,
    wide: &Backend,
    bits: u8,
    rounding: zkie_core::protocols::division::constant_floor::Rounding,
    delta: &[i64],
    table: &[i64],
    table_root: &Commitment,
    table_data: &ProverData,
    binding: &[u8],
) -> Result<(Vec<i64>, LookupProof, LookupWitness), &'static str> {
    prove_lookup_reusing_table_precision(
        small,
        wide,
        bits,
        rounding,
        PROBABILITY_FRACTION_BITS,
        delta,
        table,
        table_root,
        table_data,
        binding,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn prove_lookup_reusing_table_precision(
    small: &Backend,
    wide: &Backend,
    bits: u8,
    rounding: zkie_core::protocols::division::constant_floor::Rounding,
    output_bits: u8,
    delta: &[i64],
    table: &[i64],
    table_root: &Commitment,
    table_data: &ProverData,
    binding: &[u8],
) -> Result<(Vec<i64>, LookupProof, LookupWitness), &'static str> {
    let _scope = zkie_core::metrics::Scope::new("exp-lookup");
    let (n, wide_len, cutoff) = checked(bits, small, wide)?;
    if !(10..=20).contains(&output_bits)
        || binding.is_empty()
        || delta.len() != n
        || table.len() != cutoff as usize + 1
        || table[0] != 0
        || table
            .iter()
            .any(|&v| !(0..=(1 << output_bits)).contains(&v))
    {
        return Err("softmax lookup input");
    }
    let rw = rescale::compute(delta, SCORE_FRACTION_BITS - bits, rounding)?;
    let (rr, rd) = rescale::commit_witness(small, &rw)?;
    let rp = rescale::prove(
        &GraphBoundary,
        small,
        &rr,
        &rd,
        &rw,
        SCORE_FRACTION_BITS - bits,
        rounding,
    )?;
    let shifted: Vec<i64> = rw.quotient.iter().map(|&v| v + cutoff).collect();
    let max_config = bounded_max::Config { bits: bits + 11 };
    let mw = bounded_max::compute(&shifted, &vec![0; n], max_config)?;
    let (mr, md) = bounded_max::commit_public_constant(small, &mw, max_config, 0)?;
    let mp =
        bounded_max::prove_public_constant(&GraphBoundary, small, max_config, 0, &mr, &md, &mw)?;
    let offset = offset_statement(&rr, &mr, cutoff)?;
    let cp = affine::prove(
        &GraphBoundary,
        affine::Version::Variables(small.num_variables()),
        small,
        &offset,
        &[md.column(bounded_max::LEFT)?.clone(), rd.quotient.clone()],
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
        mr.column(bounded_max::OUTPUT)?,
        md.column(bounded_max::OUTPUT)?.clone(),
        index_i64,
        0,
        bits + 5,
    )?;
    let high = range::prove(
        &GraphBoundary,
        small,
        mr.column(bounded_max::OUTPUT)?,
        md.column(bounded_max::OUTPUT)?.clone(),
        index_i64,
        -(cutoff - 1),
        bits + 5,
    )?;
    let mut padded_table: Vec<Scalar> = table.iter().map(|&v| Scalar::new(v as u64)).collect();
    padded_table.resize(wide_len, Scalar::new(0));
    let roots = lookup::Roots {
        index: mr.column(bounded_max::OUTPUT)?.clone(),
        value: value_root.clone(),
        table: table_root.clone(),
    };
    let data = lookup::Data {
        index: md.column(bounded_max::OUTPUT)?.clone(),
        value: value_data.clone(),
        table: table_data.clone(),
    };
    let lp = lookup::prove_heterogeneous(
        &GraphBoundary,
        small,
        wide,
        &roots,
        &data,
        &indices,
        &small_value,
        &padded_table,
        binding,
    )?;
    let witness = LookupWitness {
        input: rd.numerator.clone(),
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
            index_low: low,
            index_high: high,
            lookup_roots: roots,
            lookup_proof: lp,
            value_root,
        },
        witness,
    ))
}
/// Checks only this component. A successful return does not close graph claims.
pub fn verify_lookup(
    small: &Backend,
    wide: &Backend,
    bits: u8,
    rounding: zkie_core::protocols::division::constant_floor::Rounding,
    expected_table: &Commitment,
    binding: &[u8],
    p: &LookupProof,
) -> Result<(), &'static str> {
    let _scope = zkie_core::metrics::Scope::new("exp-lookup");
    let (_, _, cutoff) = checked(bits, small, wide)?;
    if binding.is_empty() || &p.lookup_roots.table != expected_table {
        return Err("softmax table binding");
    }
    rescale::verify(
        &GraphBoundary,
        small,
        &p.rounded,
        SCORE_FRACTION_BITS - bits,
        rounding,
        &p.rounded_proof,
    )?;
    bounded_max::verify_public_constant(
        &GraphBoundary,
        small,
        bounded_max::Config { bits: bits + 11 },
        0,
        &p.clamped,
        &p.clamped_proof,
    )?;
    affine::verify(
        &GraphBoundary,
        affine::Version::Variables(small.num_variables()),
        small,
        &offset_statement(&p.rounded, &p.clamped, cutoff)?,
        &p.offset_proof,
    )?;
    range::verify(
        &GraphBoundary,
        small,
        p.clamped.column(bounded_max::OUTPUT)?,
        0,
        bits + 5,
        &p.index_low,
    )?;
    range::verify(
        &GraphBoundary,
        small,
        p.clamped.column(bounded_max::OUTPUT)?,
        -(cutoff - 1),
        bits + 5,
        &p.index_high,
    )?;
    if &p.lookup_roots.index != p.clamped.column(bounded_max::OUTPUT)?
        || p.lookup_roots.value != p.value_root
    {
        return Err("softmax lookup query binding");
    }
    lookup::verify_heterogeneous(
        &GraphBoundary,
        small,
        wide,
        &p.lookup_roots,
        &p.lookup_proof,
        binding,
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
        self.clamped
            .research_swap(bounded_max::LEFT, bounded_max::OUTPUT);
    }
}
