//! Tensor causal Softmax: one shared row C, one EXP lookup, and row normalization.
use super::{lookup, mask, normalization, rows, CausalSoftmax, Config, Tables};
use crate::node::data_node::GraphBoundary;
use zkie_core::pcs::whir::{Backend, Commitment, ProverData, Scalar};
use zkie_core::protocols::{
    arithmetic::affine_broadcast as affine, opening::OpeningRole, range, tensor::axis_map::AxisMap,
};
const B: i64 = super::SCORE_BOUND;
const C_MAX: i64 =
    super::SCORE_BOUND + ((super::EXP_CLIP_MAGNITUDE as i64) << super::SCORE_FRACTION_BITS);
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    mask: mask::Proof,
    c: Commitment,
    c_low: range::Proof,
    c_high: range::Proof,
    c_padding: mask::Proof,
    lookup: lookup::LookupProof,
    rows: rows::RowsProof,
    normalization: Option<normalization::Proof>,
    delta: affine::Proof,
}
impl Proof {
    pub fn output_root(&self) -> &Commitment {
        self.rows.masked_root()
    }
    pub fn c_root(&self) -> Option<&Commitment> {
        Some(&self.c)
    }
}
pub struct Witness {
    pub output: ProverData,
    pub timings: Vec<(&'static str, u128)>,
}
fn signed(v: i64) -> Scalar {
    range::signed(v)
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
    out.extend_from_slice(b"zkie-causal-softmax-proof-v5-joint-clipped-rescale");
    out.extend_from_slice(&(valid_length as u64).to_le_bytes());
    out.extend_from_slice(&(c.heads as u64).to_le_bytes());
    out.extend_from_slice(&(c.tokens as u64).to_le_bytes());
    out.extend_from_slice(
        &bincode::serialize(&c.rounding).map_err(|_| "softmax rounding encoding")?,
    );
    out.push(c.score_fraction_bits);
    out.push(c.exp_fraction_bits);
    out.push(c.probability_fraction_bits);
    out.push(c.exp_clip_magnitude);
    out.extend_from_slice(&c.normalization_tolerance.to_le_bytes());
    out.extend_from_slice(&c.probability_error_budget.to_le_bytes());
    out.extend_from_slice(&c.output_table_sha256);
    Ok(out)
}
fn delta_statement<'a>(
    tensor: &'a Backend,
    rows: &'a Backend,
    masked: &'a Commitment,
    c: &'a Commitment,
    d: &'a Commitment,
    tokens: usize,
) -> Result<affine::Statement<'a>, &'static str> {
    let full = AxisMap::new(
        tensor.num_variables(),
        (0..tensor.num_variables()).collect(),
    )?;
    let key_bits = tokens.trailing_zeros() as usize;
    let row = AxisMap::new(
        tensor.num_variables(),
        (key_bits..key_bits + rows.num_variables()).collect(),
    )?;
    Ok(affine::Statement {
        columns: vec![
            affine::Column {
                backend: tensor,
                root: d,
                coefficient: signed(1),
                role: OpeningRole::Dynamic,
                map: full.clone(),
                zero_axes: Vec::new(),
            },
            affine::Column {
                backend: tensor,
                root: masked,
                coefficient: signed(-1),
                role: OpeningRole::Dynamic,
                map: full,
                zero_axes: Vec::new(),
            },
            affine::Column {
                backend: rows,
                root: c,
                coefficient: signed(1),
                role: OpeningRole::Dynamic,
                map: row,
                zero_axes: Vec::new(),
            },
        ],
        constant: signed(0),
    })
}
fn delta_virtual_statement<'a>(
    tensor: &'a Backend,
    rows: &'a Backend,
    c: &'a Commitment,
    d: &'a Commitment,
    tokens: usize,
) -> Result<affine::Statement<'a>, &'static str> {
    let full = AxisMap::new(
        tensor.num_variables(),
        (0..tensor.num_variables()).collect(),
    )?;
    let key_bits = tokens.trailing_zeros() as usize;
    let row = AxisMap::new(
        tensor.num_variables(),
        (key_bits..key_bits + rows.num_variables()).collect(),
    )?;
    Ok(affine::Statement {
        columns: vec![
            affine::Column {
                backend: tensor,
                root: d,
                coefficient: signed(1),
                role: OpeningRole::Dynamic,
                map: full,
                zero_axes: Vec::new(),
            },
            affine::Column {
                backend: rows,
                root: c,
                coefficient: signed(1),
                role: OpeningRole::Dynamic,
                map: row,
                zero_axes: Vec::new(),
            },
        ],
        constant: signed(0),
    })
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
    let t = std::time::Instant::now();
    let (mask_root, mask_proof, mask_w) =
        mask::prove(tensor, &padded, score_root, score_data, &mask)?;
    timings.push(("softmax_mask_prove", t.elapsed().as_nanos()));
    let mut cs = trace.c.clone();
    cs.resize(nr, -B);
    if cs.iter().any(|&v| !(-B..=C_MAX).contains(&v)) {
        return Err("softmax C range");
    }
    let mut cfull = Vec::with_capacity(n);
    for &v in &cs {
        cfull.extend(std::iter::repeat_n(v, cfg.tokens));
    }
    let row_values: Vec<_> = cs.iter().copied().map(signed).collect();
    let (c, cd) = rows_b
        .commit(&row_values, &mut rows_b.context())
        .map_err(|_| "softmax C commit")?;
    let t = std::time::Instant::now();
    let c_low = range::prove(&GraphBoundary, rows_b, &c, cd.clone(), &cs, -B, 62)?;
    let c_high = range::prove(
        &GraphBoundary,
        rows_b,
        &c,
        cd.clone(),
        &cs,
        C_MAX - ((1i64 << 62) - 1),
        62,
    )?;
    let (active_root, _, active) =
        normalization::active(rows_b, cfg.heads, cfg.tokens, valid_length)?;
    let (checked_active_root, c_padding, _) =
        mask::prove_bounded(rows_b, &cs, &c, &cd, &active, C_MAX)?;
    if checked_active_root != active_root || c_padding.masked_root() != &c {
        return Err("softmax padded C");
    }
    let masked_scores: Vec<i64> = padded
        .iter()
        .zip(&mask)
        .map(|(&x, &m)| if m == 1 { x } else { -B })
        .collect();
    let deltas: Vec<i64> = masked_scores
        .iter()
        .zip(&cfull)
        .map(|(&x, &y)| x - y)
        .collect();
    timings.push(("softmax_c_constraints_prove", t.elapsed().as_nanos()));
    let t = std::time::Instant::now();
    let (raw, lp, lw) = lookup::prove_lookup_reusing_table_precision(
        tensor,
        output_wide,
        cfg.exp_fraction_bits,
        cfg.exp_clip_magnitude,
        cfg.rounding,
        cfg.probability_fraction_bits,
        &deltas,
        tables.output,
        table_root,
        table_data,
        &bind,
    )?;
    timings.push(("softmax_exp_lookup_prove", t.elapsed().as_nanos()));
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
    let d = lp.input_root().ok_or("softmax delta root")?;
    let statement = delta_statement(tensor, rows_b, mask_proof.masked_root(), &c, d, cfg.tokens)?;
    let dp = affine::prove(
        &GraphBoundary,
        tensor,
        &statement,
        &[lw.input, mask_w.masked, cd],
        &bind,
    )?;
    timings.push(("softmax_binding_prove", t.elapsed().as_nanos()));
    Ok((
        out[..expected.0.len()].to_vec(),
        mask_root,
        Proof {
            mask: mask_proof,
            c,
            c_low,
            c_high,
            c_padding,
            lookup: lp,
            rows: rp,
            normalization: Some(np),
            delta: dp,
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
    let t = std::time::Instant::now();
    mask::verify(tensor, score_root, mask_root, &p.mask)?;
    timings.push(("softmax_mask_verify", t.elapsed().as_nanos()));
    let t = std::time::Instant::now();
    range::verify(&GraphBoundary, rows_b, &p.c, -B, 62, &p.c_low)?;
    range::verify(
        &GraphBoundary,
        rows_b,
        &p.c,
        C_MAX - ((1i64 << 62) - 1),
        62,
        &p.c_high,
    )?;
    let (active_root, _, _) = normalization::active(rows_b, cfg.heads, cfg.tokens, valid_length)?;
    mask::verify(rows_b, &p.c, &active_root, &p.c_padding)?;
    if p.c_padding.masked_root() != &p.c {
        return Err("softmax padded C");
    }
    timings.push(("softmax_c_constraints_verify", t.elapsed().as_nanos()));
    let t = std::time::Instant::now();
    lookup::verify_lookup(
        tensor,
        output_wide,
        cfg.exp_fraction_bits,
        cfg.exp_clip_magnitude,
        cfg.rounding,
        output_table,
        &bind,
        &p.lookup,
    )?;
    timings.push(("softmax_exp_lookup_verify", t.elapsed().as_nanos()));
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
    let d = p.lookup.input_root().ok_or("softmax delta root")?;
    let statement = delta_statement(tensor, rows_b, p.mask.masked_root(), &p.c, d, cfg.tokens)?;
    affine::verify(&GraphBoundary, tensor, &statement, &p.delta, &bind)?;
    timings.push(("softmax_binding_verify", t.elapsed().as_nanos()));
    Ok(timings)
}
#[cfg(feature = "research-test-hooks")]
impl Proof {
    pub fn research_wrong_mask(&mut self) {
        std::mem::swap(&mut self.mask, &mut self.c_padding);
    }
    pub fn research_wrong_c(&mut self) {
        self.c = self.mask.masked_root().clone();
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
    c: Commitment,
    c_low: range::Proof,
    c_high: range::Proof,
    c_padding: mask::ActivePaddingProof,
    lookup: lookup::LookupProof,
    rows: rows::VirtualRowsProof,
    delta: affine::Proof,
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
    let mut cs = trace.c.clone();
    cs.resize(nr, -B);
    if cs.iter().any(|&v| !(-B..=C_MAX).contains(&v)) {
        return Err("softmax C range");
    }
    let mut cfull = Vec::with_capacity(n);
    for &v in &cs {
        cfull.extend(std::iter::repeat_n(v, cfg.tokens));
    }
    let row_values: Vec<_> = cs.iter().copied().map(signed).collect();
    let (c, cd) = rows_b
        .commit(&row_values, &mut rows_b.context())
        .map_err(|_| "softmax C commit")?;
    let t = std::time::Instant::now();
    let c_low = range::prove(&GraphBoundary, rows_b, &c, cd.clone(), &cs, -B, 62)?;
    let c_high = range::prove(
        &GraphBoundary,
        rows_b,
        &c,
        cd.clone(),
        &cs,
        C_MAX - ((1i64 << 62) - 1),
        62,
    )?;
    let active_rule = crate::node::data_node::public_tensor::ActiveRows::new(
        cfg.heads,
        cfg.tokens,
        valid_length,
    )?;
    let c_padding = mask::prove_active_padding(rows_b, &cs, &c, &cd, active_rule, &bind)?;
    let masked_scores: Vec<i64> = padded
        .iter()
        .zip(&mask)
        .map(|(&x, &m)| if m == 1 { x } else { -B })
        .collect();
    let deltas: Vec<i64> = masked_scores
        .iter()
        .zip(&cfull)
        .map(|(&x, &y)| x - y)
        .collect();
    timings.push(("softmax_c_constraints_prove", t.elapsed().as_nanos()));
    let t = std::time::Instant::now();
    let (raw, lp, lw) = lookup::prove_lookup_reusing_table_precision(
        tensor,
        output_wide,
        cfg.exp_fraction_bits,
        cfg.exp_clip_magnitude,
        cfg.rounding,
        cfg.probability_fraction_bits,
        &deltas,
        tables.output,
        table_root,
        table_data,
        &bind,
    )?;
    timings.push(("softmax_exp_lookup_prove", t.elapsed().as_nanos()));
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
    let d = lp.input_root().ok_or("softmax delta root")?;
    let statement = delta_virtual_statement(tensor, rows_b, &c, d, cfg.tokens)?;
    let (dp, masked_claim) = affine::prove_virtual_column(
        &GraphBoundary,
        tensor,
        &statement,
        &[lw.input, cd],
        &bind,
        signed(-1),
    )?;
    timings.push(("softmax_binding_prove", t.elapsed().as_nanos()));
    let t = std::time::Instant::now();
    let (mask_proof, score_claim) =
        mask::prove_virtual(tensor, &padded, rule, &masked_claim, &bind)?;
    timings.push(("softmax_mask_prove", t.elapsed().as_nanos()));
    Ok((
        out[..expected.0.len()].to_vec(),
        VirtualProof {
            mask: mask_proof,
            c,
            c_low,
            c_high,
            c_padding,
            lookup: lp,
            rows: rp,
            delta: dp,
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
    let t = std::time::Instant::now();
    range::verify(&GraphBoundary, rows_b, &p.c, -B, 62, &p.c_low)?;
    range::verify(
        &GraphBoundary,
        rows_b,
        &p.c,
        C_MAX - ((1i64 << 62) - 1),
        62,
        &p.c_high,
    )?;
    let active_rule = crate::node::data_node::public_tensor::ActiveRows::new(
        cfg.heads,
        cfg.tokens,
        valid_length,
    )?;
    mask::verify_active_padding(rows_b, &p.c, active_rule, &bind, &p.c_padding)?;
    timings.push(("softmax_c_constraints_verify", t.elapsed().as_nanos()));
    let t = std::time::Instant::now();
    lookup::verify_lookup(
        tensor,
        output_wide,
        cfg.exp_fraction_bits,
        cfg.exp_clip_magnitude,
        cfg.rounding,
        output_table,
        &bind,
        &p.lookup,
    )?;
    timings.push(("softmax_exp_lookup_verify", t.elapsed().as_nanos()));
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
    let d = p.lookup.input_root().ok_or("softmax delta root")?;
    let statement = delta_virtual_statement(tensor, rows_b, &p.c, d, cfg.tokens)?;
    let masked_claim = affine::verify_virtual_column(
        &GraphBoundary,
        tensor,
        &statement,
        &p.delta,
        &bind,
        signed(-1),
    )?;
    timings.push(("softmax_binding_verify", t.elapsed().as_nanos()));
    let t = std::time::Instant::now();
    let score_claim = mask::verify_virtual(tensor, rule, &masked_claim, &bind, &p.mask)?;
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
        self.c = self.lookup.output_root().clone();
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
