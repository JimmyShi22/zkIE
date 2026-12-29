//! Tensor causal Softmax: one shared row C, one EXP lookup, and row normalization.
use super::{mask, normalization, rows, wide_lookup as lookup, CausalSoftmax, Config, Tables};
use crate::node::data_node::GraphBoundary;
use zkie_core::pcs::whir::{Backend, Commitment, Opening, ProverData, Scalar};
use zkie_core::protocols::{
    opening::OpeningRole,
    tensor::{axis_map::AxisMap, broadcast},
};
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    mask: mask::Proof,
    c_padding: mask::ActivePaddingProof,
    lookup: lookup::Proof,
    rows: rows::RowsProof,
    normalization: Option<normalization::Proof>,
    masked_opening: Opening,
}
impl Proof {
    pub fn output_root(&self) -> &Commitment {
        self.rows.masked_root()
    }
    pub fn c_root(&self) -> Option<&Commitment> {
        Some(self.lookup.c_root())
    }
}
pub struct Witness {
    pub output: ProverData,
    pub timings: Vec<(&'static str, u128)>,
}
fn shape(cfg: Config, rows: &Backend, tensor: &Backend) -> Result<(usize, usize), &'static str> {
    if cfg.heads == 0 || !cfg.tokens.is_power_of_two() || cfg.tokens > 512 {
        return Err("softmax proof shape");
    }
    let hp = cfg
        .heads
        .checked_next_power_of_two()
        .ok_or("softmax proof shape")?;
    let nr = hp.checked_mul(cfg.tokens).ok_or("softmax proof shape")?;
    let n = nr.checked_mul(cfg.tokens).ok_or("softmax proof shape")?;
    if 1usize.checked_shl(rows.num_variables() as u32) != Some(nr)
        || 1usize.checked_shl(tensor.num_variables() as u32) != Some(n)
    {
        return Err("softmax proof backend");
    }
    Ok((nr, n))
}
fn scoped(binding: &[u8], c: Config, valid_length: usize) -> Result<Vec<u8>, &'static str> {
    if valid_length == 0 || valid_length > c.tokens {
        return Err("softmax valid length");
    }
    if binding.is_empty() {
        return Err("softmax binding");
    }
    let mut out = binding.to_vec();
    out.extend_from_slice(b"zkie-causal-softmax-proof-v6-wide-clipped-rescale");
    out.extend_from_slice(&(valid_length as u64).to_le_bytes());
    out.extend_from_slice(&(c.heads as u64).to_le_bytes());
    out.extend_from_slice(&(c.tokens as u64).to_le_bytes());
    out.extend_from_slice(
        &bincode::serialize(&c.rounding).map_err(|_| "softmax rounding encoding")?,
    );
    out.push(c.score_fraction_bits);
    out.push(c.score_bound_bits);
    out.push(c.range_chunk_bits);
    out.extend_from_slice(&c.c_extra.to_le_bytes());
    out.push(c.exp_fraction_bits);
    out.push(c.probability_fraction_bits);
    out.push(c.exp_clip_magnitude);
    out.extend_from_slice(&c.normalization_tolerance.to_le_bytes());
    out.extend_from_slice(&c.probability_error_budget.to_le_bytes());
    out.extend_from_slice(&c.output_table_sha256);
    Ok(out)
}
fn lookup_config(cfg: Config) -> lookup::Config {
    lookup::Config {
        score_bound_bits: cfg.score_bound_bits,
        c_extra: cfg.c_extra,
        range_chunk_bits: cfg.range_chunk_bits,
        exp_fraction_bits: cfg.exp_fraction_bits,
        exp_clip_magnitude: cfg.exp_clip_magnitude,
        output_bits: cfg.probability_fraction_bits,
    }
}
fn row_map(cfg: Config, rows: &Backend, tensor: &Backend) -> Result<AxisMap, &'static str> {
    let key_bits = cfg.tokens.trailing_zeros() as usize;
    AxisMap::new(
        tensor.num_variables(),
        (key_bits..key_bits + rows.num_variables()).collect(),
    )
}
fn full_map(tensor: &Backend) -> Result<AxisMap, &'static str> {
    AxisMap::new(
        tensor.num_variables(),
        (0..tensor.num_variables()).collect(),
    )
}
#[allow(clippy::too_many_arguments)]
pub fn prove(
    node: &CausalSoftmax,
    rows_b: &Backend,
    tensor: &Backend,
    output_wide: &Backend,
    scores: &[i64],
    expected: &super::Output,
    trace: &super::Witness,
    score_root: &Commitment,
    score_data: &ProverData,
    table_root: &Commitment,
    table_data: &ProverData,
    tables: Tables<'_>,
    binding: &[u8],
) -> Result<(Vec<i64>, Commitment, Proof, Witness), &'static str> {
    prove_with_length(
        node,
        rows_b,
        tensor,
        output_wide,
        scores,
        expected,
        trace,
        score_root,
        score_data,
        table_root,
        table_data,
        tables,
        binding,
        node.config().tokens,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn prove_with_length(
    node: &CausalSoftmax,
    rows_b: &Backend,
    tensor: &Backend,
    output_wide: &Backend,
    scores: &[i64],
    expected: &super::Output,
    trace: &super::Witness,
    score_root: &Commitment,
    score_data: &ProverData,
    table_root: &Commitment,
    table_data: &ProverData,
    tables: Tables<'_>,
    binding: &[u8],
    valid_length: usize,
) -> Result<(Vec<i64>, Commitment, Proof, Witness), &'static str> {
    let mut timings = Vec::new();
    let cfg = node.config();
    let (nr, n) = shape(cfg, rows_b, tensor)?;
    let bind = scoped(binding, cfg, valid_length)?;
    if scores.len() != cfg.heads * cfg.tokens * cfg.tokens
        || trace.c.len() != cfg.heads * cfg.tokens
        || expected.0.len() != scores.len()
    {
        return Err("softmax trace shape");
    }
    let mut padded = scores.to_vec();
    padded.resize(n, 0);
    let mask: Vec<i64> = (0..n)
        .map(|i| {
            let row = i / cfg.tokens;
            let h = row / cfg.tokens;
            let q = row % cfg.tokens;
            let k = i % cfg.tokens;
            i64::from(h < cfg.heads && q < valid_length && k < valid_length && k <= q)
        })
        .collect();
    let base = 1i64 << cfg.score_bound_bits;
    let t = std::time::Instant::now();
    let (mask_root, mask_proof, mask_w) =
        mask::prove(tensor, &padded, score_root, score_data, &mask, base)?;
    timings.push(("softmax_mask_prove", t.elapsed().as_nanos()));
    let mut cs = trace.c.clone();
    cs.resize(nr, -base);
    let masked_scores: Vec<i64> = padded
        .iter()
        .zip(&mask)
        .map(|(&x, &m)| if m == 1 { x } else { -base })
        .collect();
    let map = row_map(cfg, rows_b, tensor)?;
    let t = std::time::Instant::now();
    let (raw, lp, lw, masked_claim) = lookup::prove(
        rows_b,
        tensor,
        output_wide,
        &map,
        lookup_config(cfg),
        &masked_scores,
        &cs,
        tables.output,
        table_root,
        table_data,
        &bind,
    )?;
    timings.push(("softmax_exp_lookup_prove", t.elapsed().as_nanos()));
    let t = std::time::Instant::now();
    let active_rule = crate::node::data_node::public_tensor::ActiveRows::new(
        cfg.heads,
        cfg.tokens,
        valid_length,
    )?;
    let c_padding =
        mask::prove_active_padding(rows_b, &cs, lp.c_root(), &lw.row, active_rule, &bind, base)?;
    timings.push(("softmax_c_constraints_prove", t.elapsed().as_nanos()));
    let t = std::time::Instant::now();
    let (out, sums, mr, rp, rw) = rows::prove_rows_precision(
        rows_b,
        tensor,
        &raw,
        lp.output_root(),
        &lw.output,
        &mask,
        cfg.probability_fraction_bits,
        &bind,
    )?;
    if mr != mask_root {
        return Err("softmax mask root");
    }
    if out[..expected.0.len()] != expected.0 {
        return Err("softmax output trace");
    }
    let np = normalization::prove_with_length_precision(
        rows_b,
        cfg.heads,
        cfg.tokens,
        valid_length,
        cfg.normalization_tolerance,
        cfg.probability_fraction_bits,
        &sums,
        rp.sums_root(),
        &rw.sums,
    )?;
    timings.push(("softmax_normalization_prove", t.elapsed().as_nanos()));
    let t = std::time::Instant::now();
    let (masked_value, masked_opening) = broadcast::prove_native(
        &GraphBoundary,
        tensor,
        OpeningRole::Dynamic,
        mask_proof.masked_root(),
        &mask_w.masked,
        &full_map(tensor)?,
        &masked_claim.point,
        &bind,
    )?;
    if masked_value != masked_claim.value {
        return Err("softmax masked score claim");
    }
    timings.push(("softmax_binding_prove", t.elapsed().as_nanos()));
    Ok((
        out[..expected.0.len()].to_vec(),
        mask_root,
        Proof {
            mask: mask_proof,
            c_padding,
            lookup: lp,
            rows: rp,
            normalization: Some(np),
            masked_opening,
        },
        Witness {
            output: rw.masked,
            timings,
        },
    ))
}
#[allow(clippy::too_many_arguments)]
pub fn verify(
    cfg: Config,
    rows_b: &Backend,
    tensor: &Backend,
    output_wide: &Backend,
    score_root: &Commitment,
    mask_root: &Commitment,
    output_table: &Commitment,
    binding: &[u8],
    p: &Proof,
) -> Result<Vec<(&'static str, u128)>, &'static str> {
    verify_with_length(
        cfg,
        rows_b,
        tensor,
        output_wide,
        score_root,
        mask_root,
        output_table,
        binding,
        p,
        cfg.tokens,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn verify_with_length(
    cfg: Config,
    rows_b: &Backend,
    tensor: &Backend,
    output_wide: &Backend,
    score_root: &Commitment,
    mask_root: &Commitment,
    output_table: &Commitment,
    binding: &[u8],
    p: &Proof,
    valid_length: usize,
) -> Result<Vec<(&'static str, u128)>, &'static str> {
    let mut timings = Vec::new();
    CausalSoftmax::new(cfg)?;
    shape(cfg, rows_b, tensor)?;
    let bind = scoped(binding, cfg, valid_length)?;
    let base = 1i64 << cfg.score_bound_bits;
    let t = std::time::Instant::now();
    mask::verify(tensor, score_root, mask_root, &p.mask, base)?;
    timings.push(("softmax_mask_verify", t.elapsed().as_nanos()));
    let t = std::time::Instant::now();
    let map = row_map(cfg, rows_b, tensor)?;
    let masked_claim = lookup::verify(
        rows_b,
        tensor,
        output_wide,
        &map,
        lookup_config(cfg),
        output_table,
        &p.lookup,
        &bind,
    )?;
    timings.push(("softmax_exp_lookup_verify", t.elapsed().as_nanos()));
    let t = std::time::Instant::now();
    let active_rule = crate::node::data_node::public_tensor::ActiveRows::new(
        cfg.heads,
        cfg.tokens,
        valid_length,
    )?;
    mask::verify_active_padding(
        rows_b,
        p.lookup.c_root(),
        active_rule,
        &bind,
        &p.c_padding,
        base,
    )?;
    timings.push(("softmax_c_constraints_verify", t.elapsed().as_nanos()));
    let t = std::time::Instant::now();
    rows::verify_rows_precision(
        rows_b,
        tensor,
        p.lookup.output_root(),
        mask_root,
        cfg.probability_fraction_bits,
        &bind,
        &p.rows,
    )?;
    normalization::verify_with_length_precision(
        rows_b,
        cfg.heads,
        cfg.tokens,
        valid_length,
        cfg.normalization_tolerance,
        cfg.probability_fraction_bits,
        p.rows.sums_root(),
        p.normalization.as_ref().ok_or("missing normalization")?,
    )?;
    timings.push(("softmax_normalization_verify", t.elapsed().as_nanos()));
    let t = std::time::Instant::now();
    broadcast::verify_native(
        &GraphBoundary,
        tensor,
        OpeningRole::Dynamic,
        p.mask.masked_root(),
        &full_map(tensor)?,
        &masked_claim.point,
        masked_claim.value,
        &bind,
        &p.masked_opening,
    )?;
    timings.push(("softmax_binding_verify", t.elapsed().as_nanos()));
    Ok(timings)
}
#[cfg(feature = "research-test-hooks")]
impl Proof {
    pub fn research_wrong_mask(&mut self) {
        self.mask.research_wrong_mask();
    }
    pub fn research_wrong_c(&mut self) {
        self.lookup.row = self.mask.masked_root().clone();
    }
    pub fn research_omit_normalization_range(&mut self) {
        self.normalization = None;
    }
    pub fn research_wrong_exp(&mut self) {
        self.lookup.research_wrong_lookup_value();
    }
    pub fn research_wrong_tail(&mut self) {
        self.lookup.research_wrong_tail_binding();
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct VirtualProof {
    mask: mask::VirtualProof,
    c_padding: mask::ActivePaddingProof,
    lookup: lookup::Proof,
    rows: rows::VirtualRowsProof,
}
pub struct VirtualWitness {
    pub timings: Vec<(&'static str, u128)>,
}
#[allow(clippy::too_many_arguments)]
pub fn prove_virtual_with_length(
    node: &CausalSoftmax,
    rows_b: &Backend,
    tensor: &Backend,
    output_wide: &Backend,
    scores: &[i64],
    expected: &super::Output,
    trace: &super::Witness,
    table_root: &Commitment,
    table_data: &ProverData,
    tables: Tables<'_>,
    binding: &[u8],
    valid_length: usize,
    consumer: &crate::Claim<Vec<Scalar>, Scalar>,
) -> Result<
    (
        Vec<i64>,
        VirtualProof,
        VirtualWitness,
        zkie_core::protocols::multipoint::Evaluation,
    ),
    &'static str,
> {
    let _scope = zkie_core::metrics::Scope::new("softmax");
    let mut timings = Vec::new();
    let cfg = node.config();
    let (nr, n) = shape(cfg, rows_b, tensor)?;
    let bind = scoped(binding, cfg, valid_length)?;
    if scores.len() != cfg.heads * cfg.tokens * cfg.tokens
        || trace.c.len() != cfg.heads * cfg.tokens
        || expected.0.len() != scores.len()
    {
        return Err("softmax trace shape");
    }
    let mut padded = scores.to_vec();
    padded.resize(n, 0);
    let mask: Vec<i64> = (0..n)
        .map(|i| {
            let row = i / cfg.tokens;
            let h = row / cfg.tokens;
            let q = row % cfg.tokens;
            let k = i % cfg.tokens;
            i64::from(h < cfg.heads && q < valid_length && k < valid_length && k <= q)
        })
        .collect();
    let base = 1i64 << cfg.score_bound_bits;
    let mut cs = trace.c.clone();
    cs.resize(nr, -base);
    let masked_scores: Vec<i64> = padded
        .iter()
        .zip(&mask)
        .map(|(&x, &m)| if m == 1 { x } else { -base })
        .collect();
    let map = row_map(cfg, rows_b, tensor)?;
    let t = std::time::Instant::now();
    let (raw, lp, lw, masked_claim) = lookup::prove(
        rows_b,
        tensor,
        output_wide,
        &map,
        lookup_config(cfg),
        &masked_scores,
        &cs,
        tables.output,
        table_root,
        table_data,
        &bind,
    )?;
    timings.push(("softmax_exp_lookup_prove", t.elapsed().as_nanos()));
    let t = std::time::Instant::now();
    let active_rule = crate::node::data_node::public_tensor::ActiveRows::new(
        cfg.heads,
        cfg.tokens,
        valid_length,
    )?;
    let c_padding =
        mask::prove_active_padding(rows_b, &cs, lp.c_root(), &lw.row, active_rule, &bind, base)?;
    timings.push(("softmax_c_constraints_prove", t.elapsed().as_nanos()));
    let t = std::time::Instant::now();
    let rule = crate::node::data_node::public_tensor::CausalMask::new(
        cfg.heads,
        cfg.tokens,
        valid_length,
    )?;
    let active_rule = crate::node::data_node::public_tensor::ActiveRows::new(
        cfg.heads,
        cfg.tokens,
        valid_length,
    )?;
    let (out, rp) = rows::prove_rows_virtual(
        rows_b,
        tensor,
        &raw,
        lp.output_root(),
        &lw.output,
        &mask,
        |i| rule.value_at(i),
        active_rule,
        cfg.normalization_tolerance,
        cfg.probability_fraction_bits,
        &bind,
        consumer,
    )?;
    if out[..expected.0.len()] != expected.0 {
        return Err("softmax output trace");
    }
    timings.push(("softmax_normalization_prove", t.elapsed().as_nanos()));
    let t = std::time::Instant::now();
    let (mask_proof, score_claim) =
        mask::prove_virtual(tensor, &padded, rule, &masked_claim, &bind, base)?;
    timings.push(("softmax_mask_prove", t.elapsed().as_nanos()));
    Ok((
        out[..expected.0.len()].to_vec(),
        VirtualProof {
            mask: mask_proof,
            c_padding,
            lookup: lp,
            rows: rp,
        },
        VirtualWitness { timings },
        score_claim,
    ))
}
#[allow(clippy::too_many_arguments)]
pub fn verify_virtual_with_length(
    cfg: Config,
    rows_b: &Backend,
    tensor: &Backend,
    output_wide: &Backend,
    output_table: &Commitment,
    binding: &[u8],
    p: &VirtualProof,
    valid_length: usize,
    consumer: &crate::Claim<Vec<Scalar>, Scalar>,
) -> Result<
    (
        Vec<(&'static str, u128)>,
        zkie_core::protocols::multipoint::Evaluation,
    ),
    &'static str,
> {
    let _scope = zkie_core::metrics::Scope::new("softmax");
    let mut timings = Vec::new();
    CausalSoftmax::new(cfg)?;
    shape(cfg, rows_b, tensor)?;
    let bind = scoped(binding, cfg, valid_length)?;
    let base = 1i64 << cfg.score_bound_bits;
    let t = std::time::Instant::now();
    let map = row_map(cfg, rows_b, tensor)?;
    let masked_claim = lookup::verify(
        rows_b,
        tensor,
        output_wide,
        &map,
        lookup_config(cfg),
        output_table,
        &p.lookup,
        &bind,
    )?;
    timings.push(("softmax_exp_lookup_verify", t.elapsed().as_nanos()));
    let t = std::time::Instant::now();
    let active_rule = crate::node::data_node::public_tensor::ActiveRows::new(
        cfg.heads,
        cfg.tokens,
        valid_length,
    )?;
    mask::verify_active_padding(
        rows_b,
        p.lookup.c_root(),
        active_rule,
        &bind,
        &p.c_padding,
        base,
    )?;
    timings.push(("softmax_c_constraints_verify", t.elapsed().as_nanos()));
    let t = std::time::Instant::now();
    let rule = crate::node::data_node::public_tensor::CausalMask::new(
        cfg.heads,
        cfg.tokens,
        valid_length,
    )?;
    rows::verify_rows_virtual(
        rows_b,
        tensor,
        p.lookup.output_root(),
        |i| rule.value_at(i),
        crate::node::data_node::public_tensor::ActiveRows::new(
            cfg.heads,
            cfg.tokens,
            valid_length,
        )?,
        cfg.normalization_tolerance,
        cfg.probability_fraction_bits,
        &bind,
        consumer,
        &p.rows,
    )?;
    timings.push(("softmax_normalization_verify", t.elapsed().as_nanos()));
    let t = std::time::Instant::now();
    let score_claim = mask::verify_virtual(tensor, rule, &masked_claim, &bind, &p.mask, base)?;
    timings.push(("softmax_mask_verify", t.elapsed().as_nanos()));
    Ok((timings, score_claim))
}

#[cfg(feature = "research-test-hooks")]
impl VirtualProof {
    pub fn research_wrong_merge(&mut self) {
        self.rows.research_wrong_merge();
    }
    pub fn research_omit_merge(&mut self) {
        self.rows.research_omit_merge();
    }
    pub fn research_omit_reduction(&mut self) {
        self.rows.research_omit_reduction();
    }
    pub fn research_wrong_mask(&mut self) {
        self.mask.research_wrong_mask();
    }
    pub fn research_wrong_c(&mut self) {
        self.lookup.row = self.lookup.output_root().clone();
    }
    pub fn research_omit_normalization_range(&mut self) {
        self.rows.research_omit_normalization();
    }
    pub fn research_wrong_exp(&mut self) {
        self.lookup.research_wrong_lookup_value();
    }
    pub fn research_wrong_tail(&mut self) {
        self.lookup.research_wrong_tail_binding();
    }
}

/// Forward-trace witness collection; no proof or challenge is evaluated here.
pub fn collect_witnesses(
    node: &CausalSoftmax,
    rows: &Backend,
    tensor: &Backend,
    table: &Backend,
    scores: &[i64],
    trace: &super::Witness,
    output_table: &[i64],
    binding: &[u8],
    valid_length: usize,
) -> Result<(), &'static str> {
    let cfg = node.config();
    let (nr, n) = shape(cfg, rows, tensor)?;
    let bind = scoped(binding, cfg, valid_length)?;
    if scores.len() != cfg.heads * cfg.tokens * cfg.tokens
        || trace.c.len() != cfg.heads * cfg.tokens
    {
        return Err("softmax preparation shape");
    }
    let base = 1i64 << cfg.score_bound_bits;
    let rule = crate::node::data_node::public_tensor::CausalMask::new(
        cfg.heads,
        cfg.tokens,
        valid_length,
    )?;
    let masked: Vec<_> = (0..n)
        .map(|i| {
            if rule.value_at(i) == Scalar::new(1) {
                scores[i]
            } else {
                -base
            }
        })
        .collect();
    let mut cs = trace.c.clone();
    cs.resize(nr, -base);
    lookup::collect_witnesses(
        rows,
        tensor,
        table,
        &row_map(cfg, rows, tensor)?,
        lookup_config(cfg),
        &masked,
        &cs,
        output_table,
        &bind,
    )?;
    let mut probabilities = vec![0; n];
    if trace.output_index.len() != scores.len() {
        return Err("softmax preparation indices");
    }
    for (i, &index) in trace.output_index.iter().enumerate() {
        if rule.value_at(i) == Scalar::new(1) {
            probabilities[i] = *output_table
                .get(
                    usize::try_from(
                        (i128::from(index)
                            + (i128::from(cfg.exp_clip_magnitude) << cfg.exp_fraction_bits))
                            .max(0),
                    )
                    .map_err(|_| "softmax index")?,
                )
                .ok_or("softmax index")?;
        }
    }
    rows::collect_virtual(
        rows,
        tensor,
        &probabilities,
        crate::node::data_node::public_tensor::ActiveRows::new(
            cfg.heads,
            cfg.tokens,
            valid_length,
        )?,
        cfg.normalization_tolerance,
        cfg.probability_fraction_bits,
        &bind,
    )
}
