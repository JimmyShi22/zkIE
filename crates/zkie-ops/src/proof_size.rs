//! How large is a shard-DAG proof, and which part of it is large?
//!
//! This walks the [`ShardDagProof`] structure and counts **field elements**
//! rather than serialising. That is deliberate and it is the more useful
//! quantity: wrapping the transcript in a SNARK costs constraints roughly in
//! proportion to its field elements, while a `bincode` framing byte is not
//! in-circuit. The number this reports is therefore an input to wrap cost,
//! **not** a wire size, and callers must not quote it as one. (Since the proof
//! structs now derive `Serialize`, `bincode::serialize(&proof).len()` is easy to
//! reach for and badly wrong — it drags in `cross_tensors`, the raw witness a
//! verifier never receives. This file exists to give the honest number.)
//!
//! ## The completeness guard
//!
//! An incomplete walk silently under-reports, and an under-reported proof size
//! is worse than no measurement. So **every struct below is destructured without
//! `..`, and the `OpProof` match carries no wildcard.** Adding a field or a
//! variant then fails to compile instead of being silently counted as zero.
//!
//! ## Ported to zkIE HEAD (`@9eaa8f1`) — what changed since the Oct sizer
//!
//! The prover's proof structure moved on since this sizer was first written
//! (Oct `@7e1678e`). The port re-derives every counter against the current
//! structs; the material changes are:
//!   * `OpProof::Lookup` is now payload-free — the per-op lookup proof moved to
//!     the shard-level `witness_columns` / `table_columns` (counted in
//!     `add_shard`), so lookups are batched per shard rather than per op.
//!   * `FractionalProof` gained `full_r`; `SoftmaxRoundedProof`,
//!     `Layernorm*`, `RmsNormProof`, `RoPEProof` and `TopKSelectProof` were
//!     restructured (the lookup/range sub-proofs they used to carry are gone or
//!     replaced by `RangeDecompProof`).
//!   * New ops: `Argmax`, `Scatter`, `Gather`, `BatchedMatMul`, `GatherMatMul`,
//!     and four payload-free index ops (`IdxBroadcast`/`CombineIdx`/`PadIdx`/
//!     `BroadcastScale`).
//!
//! ## The accounting rule: count only what the verifier reads
//!
//! The honest proof size is the data the verifier consumes, not every field the
//! prover happens to park in the (serializable) proof struct. The Oct sizer
//! applied this already — it excluded `cross_tensors` (raw witness). On HEAD the
//! same trap reappears inside the new lookup machinery: a `WitnessColumn` /
//! `TableColumn` carries the full lookup columns (`x`/`y`/`num`/`m`/`point`),
//! but the verifier (`verify_shard_precomputed` → `verify_lookup_split`) reads
//! **only each column's `.proof`** (a `FractionalProof`) plus its `table` id.
//! Likewise `TopKSelectProof::sel` (the selection matrix) and `ScatterAddProof`'s
//! gather columns are witness: `verify_topk` / `verify_scatter_add` never read
//! them. `verify_argmax` reads one `topk.sel` value per row when `sel_evals` is
//! empty, which is what the plain prover produces, so those values count.
//! Counting those raw columns inflates the figure ~400x — the very bincode trap
//! this file exists to avoid — so they are destructured to `_` with the reason.
//!
//! Within what the verifier *does* read: a `Goldilocks` is one field element; a
//! transmitted `Vec<Goldilocks>` (sumcheck rounds, final evals, opening points,
//! logup challenge vectors `r`/`r_*`/`*_ch`) counts by length; Fiat–Shamir
//! challenges the verifier re-derives count zero. `usize`/`T` tensor ids and
//! `u32` output indices are reported under `tensor_ids` (4 bytes), not folded
//! into the field-element total.
//!
//! The read-sets of Scatter, Gather, BatchedMatMul, GatherMatMul, the permutation
//! and the argmax fallback were confirmed against the verifiers in review
//! (JimmyShi22, PR #48), and each has a test below. A passing `verify` on the
//! full in-memory proof does not show that an excluded field could be dropped
//! from a transmitted object; the tests pin the accounting rule instead.

use std::collections::BTreeMap;

use zkie_core::common::batched_matmul::{BatchedMatmulProof, GatherMatMulProof};
use zkie_core::common::field::Goldilocks;
use zkie_core::common::logup_gkr::{FractionalLayer, FractionalProof, PermutationProof};
use zkie_core::common::matmul::MatmulProof;
use zkie_core::common::same_poly::SamePolyProof;
use zkie_core::common::sumcheck::{RoundPoly, SumcheckProof, VirtualProof};

use crate::compose::{OpProof, OpShardProof, ShardDagProof, TableColumn, WitnessColumn};
use crate::gather::ScatterAddProof;
use crate::layer_norm_centered::LayerNormCenteredProof;
use crate::layernorm_chain::LayernormChainProof;
use crate::projection::ProjectionProof;
use crate::rms_norm::RmsNormProof;
use crate::rope::RoPEProof;
use crate::scatter::ScatterProof;
use crate::softmax_scaled::SoftmaxRoundedProof;
use crate::topk::{ArgmaxProof, RangeDecompProof, TopKSelectProof};

/// A Goldilocks element is 8 bytes on the wire and one value in-circuit.
pub const FE_BYTES: usize = 8;

/// Where a proof's field elements are.
#[derive(Default, Debug, Clone)]
pub struct ProofSize {
    /// Field elements inside the per-op proofs.
    pub op_proof_fe: usize,
    /// Field elements in the raw `(tensor, point, eval)` claims. The verifier
    /// reads these (`verify_shard_dag` touches `shard.claims`), so they count.
    pub claims_fe: usize,
    /// Field elements in the within-shard `same_poly` bindings.
    pub shard_binds_fe: usize,
    /// Field elements in the cross-shard `same_poly` bindings.
    pub cross_binds_fe: usize,
    /// Field elements in the shard-level lookup witness columns (HEAD).
    pub witness_cols_fe: usize,
    /// Field elements in the shard-level lookup table columns (HEAD).
    pub table_cols_fe: usize,
    /// Tensor ids and `u32` output indices. Indices rather than field elements,
    /// reported separately rather than folded into the total.
    pub tensor_ids: usize,
    /// Field elements per bucket (`OpProof` variant, plus the two column kinds).
    pub fe_by_op: BTreeMap<&'static str, usize>,
    /// How many of each bucket appeared.
    pub count_by_op: BTreeMap<&'static str, usize>,
    pub shards: usize,
}

impl ProofSize {
    /// Total field elements. Excludes tensor ids, which are not field elements.
    pub fn total_fe(&self) -> usize {
        self.op_proof_fe
            + self.claims_fe
            + self.shard_binds_fe
            + self.cross_binds_fe
            + self.witness_cols_fe
            + self.table_cols_fe
    }
    /// Total bytes, counting one field element as 8 and one tensor id as 4.
    /// An information-content figure, **not** a serialised size.
    pub fn total_bytes(&self) -> usize {
        self.total_fe() * FE_BYTES + self.tensor_ids * 4
    }
}

// ---- leaves -----------------------------------------------------------------

fn round_poly_fe(p: &RoundPoly) -> usize {
    let RoundPoly { c0: _, c1: _, c2: _ } = p;
    3
}

fn sumcheck_fe(p: &SumcheckProof) -> usize {
    let SumcheckProof { rounds, f_eval: _, h_eval: _ } = p;
    rounds.iter().map(round_poly_fe).sum::<usize>() + 2
}

fn virtual_fe(p: &VirtualProof) -> usize {
    let VirtualProof { rounds, final_evals } = p;
    rounds.iter().map(Vec::len).sum::<usize>() + final_evals.len()
}

fn same_poly_fe(p: &SamePolyProof) -> usize {
    let SamePolyProof { coeffs, proof, merged_point, merged_eval: _ } = p;
    coeffs.len() + virtual_fe(proof) + merged_point.len() + 1
}

fn matmul_fe(p: &MatmulProof) -> usize {
    let MatmulProof { claimed: _, sumcheck } = p;
    1 + sumcheck_fe(sumcheck)
}

fn fractional_layer_fe(l: &FractionalLayer) -> usize {
    let FractionalLayer { r, c: _, proof } = l;
    r.len() + 1 + virtual_fe(proof)
}

fn fractional_fe(p: &FractionalProof) -> usize {
    // `full_r` (the merged challenge point) counts zero. The plain verifiers
    // (`verify_fractional_chain_core`, so `verify_lookup_split`) never read it,
    // and `verify_committed_shard_dag` re-derives it from the transcript
    // (`ts.field_vec`) and only compares: a Fiat-Shamir challenge, not data.
    let FractionalProof { layers, final_num: _, final_den: _, full_r: _ } = p;
    layers.iter().map(fractional_layer_fe).sum::<usize>() + 2
}

// ---- composite op proofs ----------------------------------------------------

fn projection_fe(p: &ProjectionProof) -> usize {
    // Unchanged since Oct — kept identical, including the two transmitted claims.
    let ProjectionProof { matmul, affine, frac, alpha: _, beta: _, pt, u, v, ch } = p;
    matmul_fe(matmul) + virtual_fe(affine) + fractional_fe(frac) + 2 + pt.len() + u.len() + v.len() + ch.len()
}

fn softmax_fe(p: &SoftmaxRoundedProof) -> usize {
    // HEAD: the lookup `FractionalProof` and alpha/beta are gone; a transmitted
    // `claimed` scalar replaces them.
    let SoftmaxRoundedProof { row_sum, rescale, r_sum, sum_ch, r_scale, claimed: _ } = p;
    virtual_fe(row_sum) + virtual_fe(rescale) + r_sum.len() + sum_ch.len() + r_scale.len() + 1
}

fn layernorm_chain_fe(p: &LayernormChainProof) -> usize {
    // HEAD: `rsqrt`/alpha/beta dropped; a transmitted `mean_claim` added.
    let LayernormChainProof { mean_sq, out, r_mean, mean_ch, r_out, mean_claim: _ } = p;
    virtual_fe(mean_sq) + virtual_fe(out) + r_mean.len() + mean_ch.len() + r_out.len() + 1
}

fn layer_norm_centered_fe(p: &LayerNormCenteredProof) -> usize {
    // HEAD: `rstd`/alpha/beta dropped.
    let LayerNormCenteredProof { mean, centered, var, out, r_mean, mean_ch, centered_r, r_var, var_ch, r_out } = p;
    virtual_fe(mean) + virtual_fe(centered) + virtual_fe(var) + virtual_fe(out)
        + r_mean.len() + mean_ch.len() + centered_r.len() + r_var.len() + var_ch.len() + r_out.len()
}

fn rms_norm_fe(p: &RmsNormProof) -> usize {
    // HEAD: collapsed to three sumchecks + three challenge vectors.
    let RmsNormProof { trunc, out, rem_split, trunc_ch, r_out, rem_split_ch } = p;
    virtual_fe(trunc) + virtual_fe(out) + virtual_fe(rem_split) + trunc_ch.len() + r_out.len() + rem_split_ch.len()
}

fn rope_fe(p: &RoPEProof) -> usize {
    // HEAD: the two fractional range proofs and their alpha/beta are gone.
    let RoPEProof { first, second, r_first, r_second, r_out } = p;
    virtual_fe(first) + virtual_fe(second) + r_first.len() + r_second.len() + r_out.len()
}

fn range_decomp_fe(p: &RangeDecompProof) -> usize {
    // New on HEAD: three limb range proofs + a recomposition sumcheck.
    let RangeDecompProof { c0_range, c1_range, c2_range, recompose, a0: _, b0: _, a1: _, b1: _, a2: _, b2: _, r } = p;
    fractional_fe(c0_range) + fractional_fe(c1_range) + fractional_fe(c2_range) + virtual_fe(recompose) + r.len()
}

fn topk_fe(p: &TopKSelectProof) -> usize {
    // `verify_topk` reads the four sumchecks against the single point `r`, the
    // two lookup fractional chains, and the range decomposition. It never reads
    // `r_row`, the scalar bounds, `range_bits`, or `sel` (the selection matrix:
    // witness for top-k; `verify_argmax` reads one `sel` value per row in its
    // empty-`sel_evals` fallback, and `argmax_fe` counts those).
    let TopKSelectProof {
        gate_rel, d1_rel, d2_rel, row_sum, sel_range, d1_range, d2_decomp, r,
        r_row: _, a_sel: _, b_sel: _, a_d1: _, b_d1: _, range_bits: _, sel: _,
    } = p;
    virtual_fe(gate_rel) + virtual_fe(d1_rel) + virtual_fe(d2_rel) + virtual_fe(row_sum)
        + fractional_fe(sel_range) + fractional_fe(d1_range) + range_decomp_fe(d2_decomp)
        + r.len()
}

fn permutation_fe(p: &PermutationProof) -> usize {
    // `verify_permutation` is `verify_lookup_split(&a_side, &b_side)`: the raw
    // `a` / `b` columns are stored but never read.
    let PermutationProof { a_side, b_side, alpha: _, a: _, b: _ } = p;
    fractional_fe(a_side) + fractional_fe(b_side)
}

fn batched_matmul_fe(p: &BatchedMatmulProof) -> usize {
    // Like `matmul_fe`, but the sumcheck is a `VirtualProof` here.
    let BatchedMatmulProof { claimed: _, sumcheck } = p;
    1 + virtual_fe(sumcheck)
}

fn gather_matmul_fe(p: &GatherMatMulProof) -> usize {
    // `verify_gather_matmul` ends with
    // `final_evals[1] == gather_open(&proof.counts, &proof.table)`, and
    // `gather_open` traverses both for a full dot product: verifier-read.
    let GatherMatMulProof { claimed: _, sumcheck, counts, table } = p;
    1 + virtual_fe(sumcheck) + counts.len() + table.len()
}

/// `(field elements, u32 output indices)` for an argmax proof.
///
/// `verify_argmax` reads one selected value per row: `sel_evals[i]`, or, when
/// `sel_evals` is empty, `topk.sel[i * n + out[i]]`. The plain `prove_argmax`
/// leaves `sel_evals` empty and the plain composer stores it unchanged, so the
/// fallback is the path GPT-2 takes. Either way that is one field element per
/// row, and `out` has one entry per row.
fn argmax_fe(p: &ArgmaxProof) -> (usize, usize) {
    let ArgmaxProof { topk, out, sel_evals } = p;
    let selected = if sel_evals.is_empty() { out.len() } else { sel_evals.len() };
    (topk_fe(topk) + selected, out.len())
}

/// `(field elements, u32 token-id indices)` for a scatter-add / gather proof.
/// `verify_scatter_add` reads the two lookup sides, the two product sumchecks
/// and the two product points `r_prod_source` / `r_prod_target`, which go
/// straight into `verify_virtual` as the point (not rebuilt from Fiat-Shamir on
/// this path). The gather columns (`gamma`/`num_*`/`den_*`/`weighted`/`gate`/
/// `out`/`token_id`) are witness it does not read.
fn scatter_add_fe(p: &ScatterAddProof) -> (usize, usize) {
    let ScatterAddProof {
        source_side, target_side, alpha: _, gamma: _,
        num_source: _, den_source: _, num_target: _, den_target: _,
        prod_source, prod_target, r_prod_source, r_prod_target,
        weighted: _, gate: _, out: _, token_id: _,
    } = p;
    let fe = fractional_fe(source_side) + fractional_fe(target_side)
        + virtual_fe(prod_source) + virtual_fe(prod_target)
        + r_prod_source.len() + r_prod_target.len();
    (fe, 0)
}

fn scatter_fe(p: &ScatterProof) -> usize {
    let ScatterProof { perm } = p;
    permutation_fe(perm)
}

/// `(variant name, field elements, u32 index count)` for one op proof.
///
/// EXHAUSTIVE with no wildcard: a new `OpProof` variant will not compile until
/// it is sized here. The payload-free variants contribute zero fe because they
/// have no proof of their own, not because they were skipped.
pub fn op_proof_fe(p: &OpProof) -> (&'static str, usize, usize) {
    match p {
        OpProof::Transpose => ("Transpose", 0, 0),
        OpProof::Scale => ("Scale", 0, 0),
        OpProof::ScaleVec => ("ScaleVec", 0, 0),
        OpProof::ScaleGate => ("ScaleGate", 0, 0),
        OpProof::Relu => ("Relu", 0, 0),
        OpProof::SoftmaxIndex => ("SoftmaxIndex", 0, 0),
        OpProof::GeluIndex => ("GeluIndex", 0, 0),
        OpProof::StableSoftmaxIndex => ("StableSoftmaxIndex", 0, 0),
        // HEAD: Lookup carries no payload; its logup proof is now a shard-level column.
        OpProof::Lookup => ("Lookup", 0, 0),
        OpProof::IdxBroadcast => ("IdxBroadcast", 0, 0),
        OpProof::CombineIdx => ("CombineIdx", 0, 0),
        OpProof::PadIdx => ("PadIdx", 0, 0),
        OpProof::BroadcastScale => ("BroadcastScale", 0, 0),
        // The composer verifies `MatMul(mp, _, _, ch)` with `matmul_verify(mp, ch)`:
        // the two point vectors before `ch` are discarded, so not verifier-read.
        OpProof::MatMul(mm, _, _, ch) => ("MatMul", matmul_fe(mm) + ch.len(), 0),
        OpProof::Projection(pp) => ("Projection", projection_fe(pp), 0),
        OpProof::Add(vp, r) => ("Add", virtual_fe(vp) + r.len(), 0),
        OpProof::Softmax(sp) => ("Softmax", softmax_fe(sp), 0),
        OpProof::Layernorm(lp) => ("Layernorm", layernorm_chain_fe(lp), 0),
        OpProof::LayerNormCentered(lp) => ("LayerNormCentered", layer_norm_centered_fe(lp), 0),
        OpProof::RmsNorm(rp) => ("RmsNorm", rms_norm_fe(rp), 0),
        OpProof::RoPE(rp) => ("RoPE", rope_fe(rp), 0),
        OpProof::TopKSelect(tp) => ("TopKSelect", topk_fe(tp), 0),
        OpProof::Argmax(ap) => {
            let (fe, idx) = argmax_fe(ap);
            ("Argmax", fe, idx)
        }
        OpProof::Scatter(sp) => ("Scatter", scatter_fe(sp), 0),
        OpProof::Gather(gp) => {
            let (fe, idx) = scatter_add_fe(gp);
            ("Gather", fe, idx)
        }
        // Verified as `BatchedMatMul(p, u, _, ch)` / `GatherMatMul(p, u, _, ch)`:
        // `u` and `ch` are read, the third vector is discarded.
        OpProof::BatchedMatMul(bp, u, _, ch) => ("BatchedMatMul", batched_matmul_fe(bp) + u.len() + ch.len(), 0),
        OpProof::GatherMatMul(gp, u, _, ch) => ("GatherMatMul", gather_matmul_fe(gp) + u.len() + ch.len(), 0),
    }
}

/// `(field elements, tensor ids)` for one lookup witness column (HEAD).
/// `verify_lookup_split` reads only `.proof`; `x`/`y`/`num`/`point`/leaves are
/// the raw lookup column (witness) the verifier never reads. `table` is read for
/// matching (one tensor id).
fn witness_column_fe(c: &WitnessColumn) -> (usize, usize) {
    let WitnessColumn { proof, x: _, y: _, num: _, point: _, num_leaf: _, den_leaf: _, alpha: _, beta: _, table: _ } = c;
    (fractional_fe(proof), 1)
}

/// `(field elements, tensor ids)` for one lookup table column (HEAD).
/// As above: only `.proof` is verifier-read; `m` (multiplicities)/`point`/leaves
/// are witness. `table` is a tensor id.
fn table_column_fe(c: &TableColumn) -> (usize, usize) {
    let TableColumn { proof, table: _, m: _, alpha: _, beta: _, point: _, num_leaf: _, den_leaf: _ } = c;
    (fractional_fe(proof), 1)
}

fn add_shard(acc: &mut ProofSize, s: &OpShardProof) {
    let OpShardProof { ops, bound, binds, claims, witness_columns, table_columns } = s;
    for op in ops {
        let (name, fe, idx) = op_proof_fe(op);
        acc.op_proof_fe += fe;
        acc.tensor_ids += idx;
        *acc.fe_by_op.entry(name).or_insert(0) += fe;
        *acc.count_by_op.entry(name).or_insert(0) += 1;
    }
    acc.tensor_ids += bound.len();
    acc.shard_binds_fe += binds.iter().map(same_poly_fe).sum::<usize>();
    for (_t, pt, _eval) in claims {
        acc.tensor_ids += 1;
        acc.claims_fe += pt.len() + 1;
    }
    for wc in witness_columns {
        let (fe, idx) = witness_column_fe(wc);
        acc.witness_cols_fe += fe;
        acc.tensor_ids += idx;
        *acc.fe_by_op.entry("WitnessColumn").or_insert(0) += fe;
        *acc.count_by_op.entry("WitnessColumn").or_insert(0) += 1;
    }
    for tc in table_columns {
        let (fe, idx) = table_column_fe(tc);
        acc.table_cols_fe += fe;
        acc.tensor_ids += idx;
        *acc.fe_by_op.entry("TableColumn").or_insert(0) += fe;
        *acc.count_by_op.entry("TableColumn").or_insert(0) += 1;
    }
}

/// Walk a whole shard-DAG proof and report where its size is.
pub fn shard_dag_proof_size(p: &ShardDagProof) -> ProofSize {
    let ShardDagProof { shards, cross_tensors, cross_binds } = p;
    let mut acc = ProofSize { shards: shards.len(), ..Default::default() };
    for s in shards {
        add_shard(&mut acc, s);
    }
    acc.tensor_ids += cross_tensors.len();
    acc.cross_binds_fe += cross_binds.iter().map(same_poly_fe).sum::<usize>();
    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkie_core::common::field::PrimeCharacteristicRing;

    /// The leaf counters must agree with a hand count on a known shape, so a
    /// refactor that changes what `virtual_fe` includes cannot pass silently.
    #[test]
    fn leaf_counters_match_a_hand_count() {
        let vp = VirtualProof {
            rounds: vec![vec![Goldilocks::ZERO; 3], vec![Goldilocks::ZERO; 3]],
            final_evals: vec![Goldilocks::ZERO; 4],
        };
        assert_eq!(virtual_fe(&vp), 3 + 3 + 4, "2 rounds of 3 plus 4 final evals");

        let sp = SamePolyProof {
            coeffs: vec![Goldilocks::ZERO; 5],
            proof: vp,
            merged_point: vec![Goldilocks::ZERO; 2],
            merged_eval: Goldilocks::ZERO,
        };
        assert_eq!(same_poly_fe(&sp), 5 + 10 + 2 + 1);
    }

    /// The payload-free variants must contribute zero field elements. If one
    /// gains a payload this stops compiling (the match destructures it).
    #[test]
    fn the_proofless_ops_contribute_zero() {
        let free = [
            OpProof::Transpose, OpProof::Scale, OpProof::ScaleVec, OpProof::ScaleGate,
            OpProof::Relu, OpProof::SoftmaxIndex, OpProof::GeluIndex, OpProof::StableSoftmaxIndex,
            OpProof::Lookup, OpProof::IdxBroadcast, OpProof::CombineIdx, OpProof::PadIdx,
            OpProof::BroadcastScale,
        ];
        for p in &free {
            let (_name, fe, idx) = op_proof_fe(p);
            assert_eq!(fe, 0, "a payload-free variant cannot carry field elements");
            assert_eq!(idx, 0, "a payload-free variant cannot carry indices");
        }
    }

    /// total_fe must equal the sum of its buckets, so a new bucket cannot be
    /// added to the struct and left out of the total.
    #[test]
    fn total_is_the_sum_of_the_buckets() {
        let s = ProofSize {
            op_proof_fe: 7, claims_fe: 11, shard_binds_fe: 13, cross_binds_fe: 17,
            witness_cols_fe: 19, table_cols_fe: 23, tensor_ids: 100, ..Default::default()
        };
        assert_eq!(s.total_fe(), 7 + 11 + 13 + 17 + 19 + 23);
        assert_eq!(s.total_bytes(), 90 * FE_BYTES + 100 * 4);
    }

    // ---- read-set tests (JimmyShi22, PR #48 review) ---------------------------

    fn zeros(n: usize) -> Vec<Goldilocks> {
        vec![Goldilocks::ZERO; n]
    }

    /// A virtual proof of 2 rounds of 3 plus 4 final evals: 10 fe.
    fn vp10() -> VirtualProof {
        VirtualProof { rounds: vec![zeros(3), zeros(3)], final_evals: zeros(4) }
    }

    /// A fractional proof with two layers (r of 2 and 1) and a `full_r` of length `full_r`.
    fn frac(full_r: usize) -> FractionalProof {
        FractionalProof {
            layers: vec![
                FractionalLayer { r: zeros(2), c: Goldilocks::ZERO, proof: vp10() },
                FractionalLayer { r: zeros(1), c: Goldilocks::ZERO, proof: vp10() },
            ],
            final_num: Goldilocks::ZERO,
            final_den: Goldilocks::ZERO,
            full_r: zeros(full_r),
        }
    }
    /// Hand count of `frac(_)`: layers (2+1+10) + (1+1+10), plus final_num/final_den.
    const FRAC_FE: usize = (2 + 1 + 10) + (1 + 1 + 10) + 2;

    #[test]
    fn full_r_is_a_challenge_and_counts_zero() {
        assert_eq!(fractional_fe(&frac(0)), FRAC_FE);
        assert_eq!(fractional_fe(&frac(40)), FRAC_FE, "full_r is re-derived, never read as data");
    }

    #[test]
    fn unused_permutation_columns_contribute_zero() {
        let small = PermutationProof { a_side: frac(3), b_side: frac(3), alpha: Goldilocks::ZERO, a: zeros(0), b: zeros(0) };
        let big = PermutationProof { a_side: frac(3), b_side: frac(3), alpha: Goldilocks::ZERO, a: zeros(512), b: zeros(512) };
        assert_eq!(permutation_fe(&small), 2 * FRAC_FE);
        assert_eq!(permutation_fe(&big), 2 * FRAC_FE, "verify_permutation reads only a_side/b_side");
    }

    #[test]
    fn gather_matmul_counts_and_table_are_verifier_read() {
        let p = GatherMatMulProof { claimed: Goldilocks::ZERO, sumcheck: vp10(), counts: zeros(6), table: zeros(6) };
        assert_eq!(gather_matmul_fe(&p), 1 + 10 + 6 + 6, "gather_open traverses counts and table");
    }

    fn scatter_add(r_prod: usize, witness: usize) -> ScatterAddProof {
        ScatterAddProof {
            source_side: frac(0), target_side: frac(0), alpha: Goldilocks::ZERO, gamma: zeros(witness),
            num_source: zeros(witness), den_source: zeros(witness), num_target: zeros(witness), den_target: zeros(witness),
            prod_source: vp10(), prod_target: vp10(), r_prod_source: zeros(r_prod), r_prod_target: zeros(r_prod + 1),
            weighted: zeros(witness), gate: zeros(witness), out: zeros(witness), token_id: vec![0u32; witness],
        }
    }

    #[test]
    fn scatter_add_counts_the_product_points_not_the_gather_columns() {
        let (fe, _) = scatter_add_fe(&scatter_add(5, 0));
        assert_eq!(fe, 2 * FRAC_FE + 10 + 10 + 5 + 6, "r_prod_source/target are verify_virtual's point");
        let (fe_witness, _) = scatter_add_fe(&scatter_add(5, 300));
        assert_eq!(fe_witness, fe, "gather columns are witness");
        // OpProof::Gather delegates to the same helper.
        let (name, fe_gather, _) = op_proof_fe(&OpProof::Gather(scatter_add(5, 300)));
        assert_eq!((name, fe_gather), ("Gather", fe));
    }

    #[test]
    fn matmul_arms_count_only_the_vectors_the_composer_reads() {
        let mm = || MatmulProof {
            claimed: Goldilocks::ZERO,
            sumcheck: SumcheckProof {
                rounds: (0..4).map(|_| RoundPoly { c0: Goldilocks::ZERO, c1: Goldilocks::ZERO, c2: Goldilocks::ZERO }).collect(),
                f_eval: Goldilocks::ZERO,
                h_eval: Goldilocks::ZERO,
            },
        };
        let mm_fe = 1 + (4 * 3 + 2);
        // MatMul(mp, _, _, ch): only ch is read.
        let (_, a, _) = op_proof_fe(&OpProof::MatMul(mm(), zeros(0), zeros(0), zeros(7)));
        let (_, b, _) = op_proof_fe(&OpProof::MatMul(mm(), zeros(50), zeros(50), zeros(7)));
        assert_eq!((a, b), (mm_fe + 7, mm_fe + 7));

        let bmm = || BatchedMatmulProof { claimed: Goldilocks::ZERO, sumcheck: vp10() };
        // BatchedMatMul(p, u, _, ch): u and ch are read, the third vector is not.
        let (_, a, _) = op_proof_fe(&OpProof::BatchedMatMul(bmm(), zeros(3), zeros(0), zeros(7)));
        let (_, b, _) = op_proof_fe(&OpProof::BatchedMatMul(bmm(), zeros(3), zeros(50), zeros(7)));
        assert_eq!((a, b), (1 + 10 + 3 + 7, 1 + 10 + 3 + 7));

        let gmm = || GatherMatMulProof { claimed: Goldilocks::ZERO, sumcheck: vp10(), counts: zeros(2), table: zeros(2) };
        let (_, a, _) = op_proof_fe(&OpProof::GatherMatMul(gmm(), zeros(3), zeros(0), zeros(7)));
        let (_, b, _) = op_proof_fe(&OpProof::GatherMatMul(gmm(), zeros(3), zeros(50), zeros(7)));
        assert_eq!((a, b), (1 + 10 + 2 + 2 + 3 + 7, 1 + 10 + 2 + 2 + 3 + 7));
    }

    /// A proof from the plain prover leaves `sel_evals` empty, so `verify_argmax`
    /// reads one `topk.sel` value per row: those m values must be counted.
    #[test]
    fn argmax_from_the_plain_prover_counts_one_selected_value_per_row() {
        use crate::topk::{argmax_forward, prove_argmax, verify_argmax};
        use zkie_core::common::field::XorShift64;
        use zkie_core::common::fixed_point::from_i64;
        let mut rng = XorShift64::new(0x4848);
        let (m, n) = (4usize, 8usize);
        let x: Vec<Goldilocks> = (0..m * n).map(|i| from_i64((i as i64 % 53) - 26)).collect();
        let (thr, sel, gate, d1, d2, out) = argmax_forward(&x, m, n);
        let proof = prove_argmax(&x, &sel, &thr, &gate, &d1, &d2, &out, m, n, 16, &mut rng);
        assert!(proof.sel_evals.is_empty(), "the plain prover takes the fallback");
        assert!(verify_argmax(&proof, m, n));
        let (fe, idx) = argmax_fe(&proof);
        assert_eq!(fe, topk_fe(&proof.topk) + m, "one selected sel value per row");
        assert_eq!(idx, m);

        // With sel_evals present, those are what is read instead.
        let mut with_evals = proof;
        with_evals.sel_evals = zeros(m);
        let (fe2, _) = argmax_fe(&with_evals);
        assert_eq!(fe2, topk_fe(&with_evals.topk) + m);
    }
}
