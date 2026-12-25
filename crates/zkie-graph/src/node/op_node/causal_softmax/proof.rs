//! Tensor-level causal Softmax composition. The caller must bind the score,
//! tables, mask, output and instance configuration to the surrounding Model.
use super::{lookup, maximum, rows, selection};
use super::{CausalSoftmax, Config, Tables};
use crate::node::data_node::GraphBoundary;
use zkie_core::pcs::whir::{Backend, Commitment, ProverData, Scalar};
use zkie_core::protocols::{arithmetic::affine, range, tensor_broadcast as broadcast};
const B: i64 = 1 << 60;
const STEP: i64 = 1 << 37;
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    maximum: maximum::MaximumProof,
    selection: selection::SelectionProof,
    current_lookup: lookup::LookupProof,
    previous_lookup: lookup::LookupProof,
    output_lookup: Option<lookup::LookupProof>,
    current_rows: rows::RowsProof,
    previous_rows: rows::RowsProof,
    output_rows: Option<rows::RowsProof>,
    c_tensor: Commitment,
    flag_tensor: Commitment,
    c_broadcast: broadcast::Proof,
    flag_broadcast: broadcast::Proof,
    delta: affine::Proof,
    previous_delta: affine::Proof,
}
impl Proof {
    pub fn output_root(&self) -> &Commitment {
        self.output_rows
            .as_ref()
            .unwrap_or(&self.current_rows)
            .masked_root()
    }
    pub fn c_root(&self) -> Option<&Commitment> {
        self.selection.c_root()
    }
}
pub struct Witness {
    pub output: ProverData,
    pub timings: Vec<(&'static str, u128)>,
}
fn signed(v: i64) -> Scalar {
    range::signed(v)
}
fn shape(
    cfg: Config,
    rows: &Backend,
    tensor: &Backend,
) -> Result<(usize, usize, usize), &'static str> {
    if cfg.heads == 0 || !cfg.tokens.is_power_of_two() || cfg.tokens > 64 {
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
    Ok((hp, nr, n))
}
fn scoped(binding: &[u8], c: Config) -> Result<Vec<u8>, &'static str> {
    if binding.is_empty() {
        return Err("softmax binding");
    }
    let mut out = binding.to_vec();
    out.extend_from_slice(b"zkie-causal-softmax-proof-v1");
    out.extend_from_slice(&(c.heads as u64).to_le_bytes());
    out.extend_from_slice(&(c.tokens as u64).to_le_bytes());
    out.push(c.exp_fraction_bits);
    out.extend_from_slice(&c.selection_table_sha256);
    out.extend_from_slice(&c.output_table_sha256);
    Ok(out)
}
fn delta_statement(masked: &Commitment, c: &Commitment, d: &Commitment) -> affine::Statement {
    affine::Statement {
        roots: vec![d.clone(), masked.clone(), c.clone()],
        coefficients: vec![signed(1), signed(-1), signed(1)],
        constant: signed(0),
    }
}
fn previous_statement(
    delta: &Commitment,
    flag: &Commitment,
    previous: &Commitment,
) -> affine::Statement {
    affine::Statement {
        roots: vec![previous.clone(), delta.clone(), flag.clone()],
        coefficients: vec![signed(1), signed(-1), signed(-STEP)],
        constant: signed(0),
    }
}
#[allow(clippy::too_many_arguments)]
pub fn prove(
    node: &CausalSoftmax,
    rows_b: &Backend,
    tensor: &Backend,
    selection_wide: &Backend,
    output_wide: &Backend,
    scores: &[i64],
    score_root: &Commitment,
    score_data: &ProverData,
    tables: Tables<'_>,
    binding: &[u8],
) -> Result<(Vec<i64>, Commitment, Proof, Witness), &'static str> {
    let mut timings = Vec::new();
    let cfg = node.config();
    let (_, nr, n) = shape(cfg, rows_b, tensor)?;
    let bind = scoped(binding, cfg)?;
    if scores.len() != cfg.heads * cfg.tokens * cfg.tokens {
        return Err("softmax score shape");
    }
    if cfg.exp_fraction_bits == 14 && tables.selection != tables.output {
        return Err("softmax common table");
    }
    let (expected, trace) = node.compute(
        scores,
        Tables {
            selection: tables.selection,
            output: tables.output,
        },
    )?;
    let mut padded = scores.to_vec();
    padded.resize(n, 0);
    let mask: Vec<i64> = (0..n)
        .map(|i| {
            let row = i / cfg.tokens;
            let head = row / cfg.tokens;
            let q = row % cfg.tokens;
            let k = i % cfg.tokens;
            i64::from(head < cfg.heads && k <= q)
        })
        .collect();
    let t = std::time::Instant::now();
    let (maxima, mask_root, maxproof, maxw) = maximum::prove_maximum(
        rows_b, tensor, &padded, score_root, score_data, &mask, &bind,
    )?;
    timings.push(("softmax_maximum_prove", t.elapsed().as_nanos()));
    for i in 0..trace.maximum.len() {
        if maxima[i] != trace.maximum[i] {
            return Err("softmax max trace");
        }
    }
    let mut cs = trace.c;
    cs.resize(nr, -B);
    let mut offsets = trace.offset;
    offsets.resize(nr, 0);
    let flags: Vec<i64> = offsets.iter().map(|&q| i64::from(q > 0)).collect();
    let mut cfull = Vec::with_capacity(n);
    let mut ffull = Vec::with_capacity(n);
    for (&c, &f) in cs.iter().zip(&flags) {
        cfull.extend(std::iter::repeat_n(c, cfg.tokens));
        ffull.extend(std::iter::repeat_n(f, cfg.tokens));
    }
    let masked_scores: Vec<i64> = padded
        .iter()
        .zip(&mask)
        .map(|(&x, &m)| if m == 1 { x } else { -B })
        .collect();
    let deltas: Vec<i64> = masked_scores
        .iter()
        .zip(&cfull)
        .map(|(&x, &c)| x - c)
        .collect();
    let previous: Vec<i64> = deltas
        .iter()
        .zip(&ffull)
        .map(|(&x, &f)| x + f * STEP)
        .collect();
    let t = std::time::Instant::now();
    let (cur_raw, cur_l, cur_w) =
        lookup::prove_lookup(tensor, selection_wide, 14, &deltas, tables.selection, &bind)?;
    timings.push(("softmax_selection_lookup_prove", t.elapsed().as_nanos()));
    let t = std::time::Instant::now();
    let (prev_raw, prev_l, prev_w) = lookup::prove_lookup(
        tensor,
        selection_wide,
        14,
        &previous,
        tables.selection,
        &bind,
    )?;
    timings.push(("softmax_previous_lookup_prove", t.elapsed().as_nanos()));
    let t = std::time::Instant::now();
    let (_, cur_sum, cm, cur_rows, cur_rw) = rows::prove_rows(
        rows_b,
        tensor,
        &cur_raw,
        cur_l.output_root(),
        &cur_w.output,
        &mask,
        &bind,
    )?;
    timings.push(("softmax_selection_rows_prove", t.elapsed().as_nanos()));
    let t = std::time::Instant::now();
    let (_, prev_sum, pm, prev_rows, prev_rw) = rows::prove_rows(
        rows_b,
        tensor,
        &prev_raw,
        prev_l.output_root(),
        &prev_w.output,
        &mask,
        &bind,
    )?;
    timings.push(("softmax_previous_rows_prove", t.elapsed().as_nanos()));
    if cm != mask_root || pm != mask_root {
        return Err("softmax mask root");
    }
    let t = std::time::Instant::now();
    let (out, out_l, out_rows, out_w) = if cfg.exp_fraction_bits == 14 {
        let x: Vec<i64> = cur_raw.iter().zip(&mask).map(|(&v, &m)| v * m).collect();
        (x, None, None, cur_rw.masked.clone())
    } else {
        let (raw, lp, lw) = lookup::prove_lookup(
            tensor,
            output_wide,
            cfg.exp_fraction_bits,
            &deltas,
            tables.output,
            &bind,
        )?;
        let (masked, _, om, rp, rw) = rows::prove_rows(
            rows_b,
            tensor,
            &raw,
            lp.output_root(),
            &lw.output,
            &mask,
            &bind,
        )?;
        if om != mask_root {
            return Err("softmax output mask root");
        }
        (masked, Some(lp), Some(rp), rw.masked)
    };
    timings.push(("softmax_output_relation_prove", t.elapsed().as_nanos()));
    if out[..expected.0.len()] != expected.0 {
        return Err("softmax output trace");
    }
    let t = std::time::Instant::now();
    let (actual_c, sel, selw) = selection::prove_selection(
        rows_b,
        &maxima,
        &offsets,
        &cur_sum,
        &prev_sum,
        cur_rows.sums_root(),
        &cur_rw.sums,
        prev_rows.sums_root(),
        &prev_rw.sums,
    )?;
    timings.push(("softmax_c_selection_prove", t.elapsed().as_nanos()));
    if actual_c != cs || sel.maximum_root() != Some(maxproof.maximum_root()) {
        return Err("softmax selection binding");
    }
    let t = std::time::Instant::now();
    let cvals: Vec<_> = cfull.iter().copied().map(signed).collect();
    let fvals: Vec<_> = ffull.iter().copied().map(signed).collect();
    let (cr, cd) = tensor
        .commit(&cvals, &mut tensor.context())
        .map_err(|_| "softmax C broadcast commit")?;
    let (fr, fd) = tensor
        .commit(&fvals, &mut tensor.context())
        .map_err(|_| "softmax flag broadcast commit")?;
    let cb = broadcast::prove(
        &GraphBoundary,
        rows_b,
        tensor,
        sel.c_root().ok_or("softmax C root")?,
        &cr,
        &selw.c,
        &cd,
        &bind,
    )?;
    let fb = broadcast::prove(
        &GraphBoundary,
        rows_b,
        tensor,
        sel.flag_root().ok_or("softmax flag root")?,
        &fr,
        &selw.flag,
        &fd,
        &bind,
    )?;
    let delta_root = cur_l.input_root().ok_or("softmax delta root")?;
    let prev_root = prev_l.input_root().ok_or("softmax previous root")?;
    let dp = affine::prove(
        &GraphBoundary,
        affine::Version::Variables(tensor.num_variables()),
        tensor,
        &delta_statement(maxproof.masked_root(), &cr, delta_root),
        &[cur_w.input.clone(), maxw.masked, cd],
    )?;
    let pp = affine::prove(
        &GraphBoundary,
        affine::Version::Variables(tensor.num_variables()),
        tensor,
        &previous_statement(delta_root, &fr, prev_root),
        &[prev_w.input, cur_w.input, fd],
    )?;
    timings.push(("softmax_bindings_prove", t.elapsed().as_nanos()));
    Ok((
        out[..expected.0.len()].to_vec(),
        mask_root,
        Proof {
            maximum: maxproof,
            selection: sel,
            current_lookup: cur_l,
            previous_lookup: prev_l,
            output_lookup: out_l,
            current_rows: cur_rows,
            previous_rows: prev_rows,
            output_rows: out_rows,
            c_tensor: cr,
            flag_tensor: fr,
            c_broadcast: cb,
            flag_broadcast: fb,
            delta: dp,
            previous_delta: pp,
        },
        Witness {
            output: out_w,
            timings,
        },
    ))
}
#[allow(clippy::too_many_arguments)]
pub fn verify(
    cfg: Config,
    rows_b: &Backend,
    tensor: &Backend,
    selection_wide: &Backend,
    output_wide: &Backend,
    score_root: &Commitment,
    mask_root: &Commitment,
    selection_table: &Commitment,
    output_table: &Commitment,
    binding: &[u8],
    p: &Proof,
) -> Result<Vec<(&'static str, u128)>, &'static str> {
    let mut timings = Vec::new();
    shape(cfg, rows_b, tensor)?;
    let bind = scoped(binding, cfg)?;
    let t = std::time::Instant::now();
    maximum::verify_maximum(rows_b, tensor, score_root, mask_root, &bind, &p.maximum)?;
    timings.push(("softmax_maximum_verify", t.elapsed().as_nanos()));
    let t = std::time::Instant::now();
    lookup::verify_lookup(
        tensor,
        selection_wide,
        14,
        selection_table,
        &bind,
        &p.current_lookup,
    )?;
    lookup::verify_lookup(
        tensor,
        selection_wide,
        14,
        selection_table,
        &bind,
        &p.previous_lookup,
    )?;
    timings.push(("softmax_selection_lookups_verify", t.elapsed().as_nanos()));
    let t = std::time::Instant::now();
    rows::verify_rows(
        rows_b,
        tensor,
        p.current_lookup.output_root(),
        mask_root,
        &bind,
        &p.current_rows,
    )?;
    rows::verify_rows(
        rows_b,
        tensor,
        p.previous_lookup.output_root(),
        mask_root,
        &bind,
        &p.previous_rows,
    )?;
    timings.push(("softmax_selection_rows_verify", t.elapsed().as_nanos()));
    let t = std::time::Instant::now();
    selection::verify_selection(
        rows_b,
        p.current_rows.sums_root(),
        p.previous_rows.sums_root(),
        &p.selection,
    )?;
    timings.push(("softmax_c_selection_verify", t.elapsed().as_nanos()));
    if p.selection.maximum_root() != Some(p.maximum.maximum_root()) {
        return Err("softmax maximum root");
    }
    let t = std::time::Instant::now();
    if cfg.exp_fraction_bits == 14 {
        if p.output_lookup.is_some() || p.output_rows.is_some() || selection_table != output_table {
            return Err("softmax common table");
        }
    } else {
        let l = p
            .output_lookup
            .as_ref()
            .ok_or("softmax output lookup missing")?;
        let r = p
            .output_rows
            .as_ref()
            .ok_or("softmax output rows missing")?;
        lookup::verify_lookup(
            tensor,
            output_wide,
            cfg.exp_fraction_bits,
            output_table,
            &bind,
            l,
        )?;
        rows::verify_rows(rows_b, tensor, l.output_root(), mask_root, &bind, r)?;
    }
    timings.push(("softmax_output_relation_verify", t.elapsed().as_nanos()));
    let t = std::time::Instant::now();
    let c = p.selection.c_root().ok_or("softmax C root")?;
    let f = p.selection.flag_root().ok_or("softmax flag root")?;
    broadcast::verify(
        &GraphBoundary,
        rows_b,
        tensor,
        c,
        &p.c_tensor,
        &bind,
        &p.c_broadcast,
    )?;
    broadcast::verify(
        &GraphBoundary,
        rows_b,
        tensor,
        f,
        &p.flag_tensor,
        &bind,
        &p.flag_broadcast,
    )?;
    let delta = p.current_lookup.input_root().ok_or("softmax delta root")?;
    let prev = p
        .previous_lookup
        .input_root()
        .ok_or("softmax previous root")?;
    affine::verify(
        &GraphBoundary,
        affine::Version::Variables(tensor.num_variables()),
        tensor,
        &delta_statement(p.maximum.masked_root(), &p.c_tensor, delta),
        &p.delta,
    )?;
    affine::verify(
        &GraphBoundary,
        affine::Version::Variables(tensor.num_variables()),
        tensor,
        &previous_statement(delta, &p.flag_tensor, prev),
        &p.previous_delta,
    )?;
    if let Some(output) = p.output_lookup.as_ref() {
        if output.input_root() != Some(delta) {
            return Err("softmax output delta binding");
        }
    }
    timings.push(("softmax_bindings_verify", t.elapsed().as_nanos()));
    Ok(timings)
}
#[cfg(feature = "research-test-hooks")]
impl Proof {
    pub fn research_wrong_c(&mut self) {
        self.selection.research_swap_c_and_maximum();
    }
    pub fn research_omit_normalization_range(&mut self) {
        self.selection.research_omit_normalization_range();
    }
    pub fn research_wrong_exp(&mut self) {
        self.current_lookup.research_wrong_lookup_value();
    }
}
#[cfg(feature = "research-test-hooks")]
impl Proof {
    pub fn research_wrong_tail(&mut self) {
        self.current_lookup.research_wrong_tail_binding();
    }
}
