//! Wide-difference Lookup adapter; this is not a complete Softmax.
//! The caller authenticates the score source, table and C padding and must
//! route the returned masked-score claim to its producer.
use super::SCORE_FRACTION_BITS;
use crate::node::data_node::GraphBoundary;
use zkie_core::{
    pcs::whir::{Backend, Commitment, ProverData, Scalar},
    protocols::{
        division::clipped_rescale::wide,
        lookup::logup_indexed as lookup,
        multipoint::Evaluation,
        range,
        tensor::{axis_map::AxisMap, bounded_signed_limb as limb},
    },
};
#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct Config {
    pub score_bound_bits: u8,
    pub c_extra: i64,
    pub range_chunk_bits: u8,
    pub exp_fraction_bits: u8,
    pub exp_clip_magnitude: u8,
    pub output_bits: u8,
}
impl Config {
    fn validate(self, table: &Backend) -> Result<(wide::Config, usize), &'static str> {
        if !matches!(self.exp_fraction_bits, 10 | 12 | 14)
            || !(1..=16).contains(&self.exp_clip_magnitude)
            || !(10..=20).contains(&self.output_bits)
        {
            return Err("wide lookup config");
        }
        let cutoff = i64::from(self.exp_clip_magnitude) << self.exp_fraction_bits;
        let len = usize::try_from(cutoff + 1).map_err(|_| "wide lookup length")?;
        if 1usize.checked_shl(table.num_variables() as u32) != Some(len.next_power_of_two()) {
            return Err("wide lookup table domain");
        }
        Ok((
            wide::Config {
                bound_bits: self.score_bound_bits,
                extra: self.c_extra,
                shift: SCORE_FRACTION_BITS - self.exp_fraction_bits,
                cutoff,
                range_chunk_bits: self.range_chunk_bits,
            },
            len,
        ))
    }
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    pub row: Commitment,
    row_roots: limb::Roots,
    roots: wide::Roots,
    wide: wide::Proof,
    lookup_roots: lookup::Roots,
    lookup: lookup::TaggedProof,
    pub output: Commitment,
}
impl Proof {
    pub fn output_root(&self) -> &Commitment {
        &self.output
    }
    pub fn c_root(&self) -> &Commitment {
        &self.row
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_lookup_value(&mut self) {
        self.lookup.research_shift_query_value(Scalar::new(1));
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_swap_flag_tail(&mut self) {
        std::mem::swap(&mut self.roots.flag, &mut self.roots.tail);
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_swap_remainder_tail(&mut self) {
        std::mem::swap(&mut self.roots.remainder, &mut self.roots.tail);
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_tail_binding(&mut self) {
        std::mem::swap(&mut self.roots.index, &mut self.roots.tail);
    }
}
pub struct Witness {
    pub row: ProverData,
    pub output: ProverData,
}
fn scope(c: Config, request: &[u8]) -> Result<Vec<u8>, &'static str> {
    if request.is_empty() {
        return Err("wide lookup request");
    }
    let mut out = request.to_vec();
    out.extend_from_slice(b"zkie-wide-exp-lookup-v1");
    out.extend_from_slice(&bincode::serialize(&c).map_err(|_| "wide lookup encoding")?);
    Ok(out)
}
#[allow(clippy::too_many_arguments)]
pub fn prove(
    rows: &Backend,
    tensor: &Backend,
    table_backend: &Backend,
    map: &AxisMap,
    c: Config,
    masked: &[i64],
    row_values: &[i64],
    table: &[i64],
    table_root: &Commitment,
    table_data: &ProverData,
    binding: &[u8],
) -> Result<(Vec<i64>, Proof, Witness, Evaluation), &'static str> {
    let _scope = zkie_core::metrics::Scope::new("exp-lookup");
    let (wc, len) = c.validate(table_backend)?;
    let binding = scope(c, binding)?;
    if table.len() != len
        || table.first() != Some(&0)
        || table.iter().any(|&x| x < 0 || x > 1i64 << c.output_bits)
    {
        return Err("wide lookup table");
    }
    if map.tensor_variables() != tensor.num_variables()
        || map.source_variables() != rows.num_variables()
        || masked.len() != 1usize << tensor.num_variables()
        || row_values.len() != 1usize << rows.num_variables()
    {
        return Err("wide lookup shape");
    }
    let row_of = |i: usize| {
        map.axes()
            .iter()
            .enumerate()
            .fold(0usize, |acc, (bit, &axis)| acc | (((i >> axis) & 1) << bit))
    };
    let rw = limb::compute(
        limb::Config {
            limb_bits: c.score_bound_bits,
            extra: c.c_extra,
        },
        row_values,
    )?;
    let row_fields: Vec<_> = row_values.iter().copied().map(range::signed).collect();
    let (row, row_data) = rows
        .commit_ready_named(&witness_source(&binding, b"C")?, &[row_fields])
        .map_err(|_| "wide C commit")?
        .pop()
        .ok_or("wide C")?;
    let (lr, ld) = limb::commit_named(rows, &rw, &witness_source(&binding, b"row-limbs")?)?;
    let ww = wide::compute(wc, masked, row_values, row_of)?;
    let (roots, data) = wide::commit_named(tensor, &ww, &witness_source(&binding, b"wide")?)?;
    let (wp, claim) = wide::prove(
        &GraphBoundary,
        rows,
        tensor,
        map,
        wc,
        &row,
        &row_data,
        &rw,
        &lr,
        &ld,
        &roots,
        &data,
        &ww,
        &binding,
    )?;
    let indices = ww
        .index
        .iter()
        .map(|&i| usize::try_from(i).map_err(|_| "wide lookup index"))
        .collect::<Result<Vec<_>, _>>()?;
    if indices.iter().any(|&i| i >= len) {
        return Err("wide lookup index");
    }
    let out = indices.iter().map(|&i| table[i]).collect::<Vec<_>>();
    let values = out
        .iter()
        .map(|&i| Scalar::new(i as u64))
        .collect::<Vec<_>>();
    let (output, od) = tensor
        .commit_ready_named(&witness_source(&binding, b"exp-output")?, &[values.clone()])
        .map_err(|_| "wide output")?
        .pop()
        .ok_or("wide output")?;
    let mut padded = table
        .iter()
        .map(|&i| Scalar::new(i as u64))
        .collect::<Vec<_>>();
    padded.resize(1 << table_backend.num_variables(), Scalar::new(0));
    let lookup_roots = lookup::Roots {
        index: roots.index.clone(),
        value: output.clone(),
        table: table_root.clone(),
    };
    let lookup_data = lookup::Data {
        index: data.index.clone(),
        value: od.clone(),
        table: table_data.clone(),
    };
    let flags: Vec<_> = ww.flag.iter().copied().map(range::signed).collect();
    let tag = lookup::TaggedWitness {
        statement: lookup::TaggedStatement {
            flag: &roots.flag,
            valid_length: len,
            endpoint: len - 1,
        },
        flag_data: &data.flag,
        flag_values: &flags,
    };
    let lp = lookup::prove_tagged_heterogeneous(
        &GraphBoundary,
        tensor,
        table_backend,
        &lookup_roots,
        &lookup_data,
        &indices,
        &values,
        &padded,
        &binding,
        &tag,
    )?;
    Ok((
        out,
        Proof {
            row,
            row_roots: lr,
            roots,
            wide: wp,
            lookup_roots,
            lookup: lp,
            output,
        },
        Witness {
            row: row_data,
            output: od,
        },
        claim,
    ))
}
pub fn verify(
    rows: &Backend,
    tensor: &Backend,
    table_backend: &Backend,
    map: &AxisMap,
    c: Config,
    expected_table: &Commitment,
    p: &Proof,
    binding: &[u8],
) -> Result<Evaluation, &'static str> {
    let _scope = zkie_core::metrics::Scope::new("exp-lookup");
    let (wc, len) = c.validate(table_backend)?;
    let binding = scope(c, binding)?;
    if &p.lookup_roots.table != expected_table
        || p.lookup_roots.index != p.roots.index
        || p.lookup_roots.value != p.output
    {
        return Err("wide lookup binding");
    }
    let receipt = lookup::verify_tagged_heterogeneous(
        &GraphBoundary,
        tensor,
        table_backend,
        &p.lookup_roots,
        &p.lookup,
        &binding,
        &lookup::TaggedStatement {
            flag: &p.roots.flag,
            valid_length: len,
            endpoint: len - 1,
        },
    )?;
    let claim = wide::verify(
        &GraphBoundary,
        rows,
        tensor,
        map,
        wc,
        &p.row,
        &p.row_roots,
        &p.roots,
        &p.wide,
        &binding,
        &receipt,
    )?;
    Ok(claim)
}

fn witness_source(binding: &[u8], role: &[u8]) -> Result<Vec<u8>, &'static str> {
    bincode::serialize(&(b"wide-lookup-witness-v1", binding, role)).map_err(|_| "wide source")
}
pub fn collect_witnesses(
    rows: &Backend,
    tensor: &Backend,
    tb: &Backend,
    map: &AxisMap,
    c: Config,
    masked: &[i64],
    row_values: &[i64],
    table: &[i64],
    binding: &[u8],
) -> Result<(), &'static str> {
    let (wc, len) = c.validate(tb)?;
    if table.len() != len {
        return Err("wide preparation table");
    }
    let binding = scope(c, binding)?;
    let row_of = |i: usize| {
        map.axes()
            .iter()
            .enumerate()
            .fold(0usize, |a, (bit, &axis)| a | (((i >> axis) & 1) << bit))
    };
    let lc = limb::Config {
        limb_bits: c.score_bound_bits,
        extra: c.c_extra,
    };
    let rw = limb::compute(lc, row_values)?;
    rows.register_ready(
        &witness_source(&binding, b"C")?,
        &[row_values.iter().copied().map(range::signed).collect()],
    )
    .map_err(|_| "C preparation")?;
    limb::collect_witnesses(rows, lc, &rw, &witness_source(&binding, b"row-limbs")?)?;
    let ww = wide::compute(wc, masked, row_values, row_of)?;
    wide::collect_witnesses(
        tensor,
        wc,
        &ww,
        &witness_source(&binding, b"wide")?,
        &binding,
    )?;
    let indices: Vec<_> = ww
        .index
        .iter()
        .map(|&i| usize::try_from(i).map_err(|_| "wide index"))
        .collect::<Result<_, _>>()?;
    let values: Vec<_> = indices
        .iter()
        .map(|&i| table.get(i).copied().map(range::signed).ok_or("wide index"))
        .collect::<Result<_, _>>()?;
    tensor
        .register_ready(&witness_source(&binding, b"exp-output")?, &[values])
        .map_err(|_| "EXP preparation")?;
    lookup::register_multiplicity(tensor, tb, &indices, &binding)
}
