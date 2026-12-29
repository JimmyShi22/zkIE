//! Feature-isolated trace inspection, historical codecs, census and negative controls.
use super::*;

impl Commitments {
    pub fn research_wrong_identity(&mut self) {
        self.identity.0[0] ^= 1;
    }
}
impl Witness {
    pub fn research_stages(&self, valid: usize) -> Vec<(&'static str, Vec<i64>)> {
        let mask = |mut v: Vec<i64>, features: usize| {
            v[valid * features..].fill(0);
            v
        };
        let mut fc = vec![0; self.gelu_raw.len() * 3072];
        for (chunk, trace) in self.gelu.traces.iter().enumerate() {
            for row in 0..valid {
                fc[row * 3072 + chunk * 1024..row * 3072 + (chunk + 1) * 1024]
                    .copy_from_slice(&trace.research_input()[row * 1024..(row + 1) * 1024]);
            }
        }
        let (ln1, qkv) = self.inner.score.research_upstream();
        let tokens = self.ln2.input.0.len();
        let head_mask = |mut v: Vec<i64>, width: usize| {
            for head in 0..12 {
                v[(head * tokens + valid) * width..(head + 1) * tokens * width].fill(0);
            }
            v
        };
        vec![
            ("ln1", mask(ln1, 768)),
            ("qkv", mask(qkv, 2304)),
            ("score", {
                let mut score = head_mask(self.inner.score_output.0.clone(), tokens);
                for h in 0..12 {
                    for row in 0..valid {
                        score[(h * tokens + row) * tokens + valid..(h * tokens + row + 1) * tokens]
                            .fill(0);
                    }
                }
                score
            }),
            ("probability", self.probabilities.clone()),
            ("context", head_mask(self.context.clone(), 64)),
            ("residual", mask(self.residual_output.clone(), 768)),
            (
                "shared-q12",
                mask(self.ln2.input.0.iter().flatten().copied().collect(), 768),
            ),
            (
                "ln2-q12",
                mask(self.ln2.output.0.iter().flatten().copied().collect(), 768),
            ),
            ("fc-q24", fc),
            (
                "projection-q26",
                mask(self.block_output.projected.clone(), 768),
            ),
            ("mlp-q12", mask(self.block_output.rounded.clone(), 768)),
        ]
    }
    pub fn research_gelu_output(&self, valid: usize) -> Vec<i64> {
        self.gelu_raw
            .iter()
            .enumerate()
            .flat_map(|(i, row)| row.iter().map(move |&v| if i < valid { v } else { 0 }))
            .collect()
    }
}
impl Proof {
    #[cfg(feature = "research-test-hooks")]
    const LEGACY_WIRE_PREFIX: &'static [u8] = b"zkie-independent-proof-v32-pcs-logup-gkr";

    /// Historical v38 transport only, isolated from the production v39 reader.
    #[cfg(feature = "research-test-hooks")]
    pub fn research_from_v38_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let payload = bytes
            .strip_prefix(b"zkie-independent-proof-v38-configured-range-strategies")
            .ok_or("v38 archive version")?;
        zkie_engine::pcs::manifest_archive::canonical(|| {
            zkie_core::pcs::whir::deferred::with_current_opening_decoding(|| {
                zkie_core::pcs::whir::layout::decode(payload)
            })
        })
    }

    /// Explicit archived-v34 reader; never a production decoder fallback.
    #[cfg(feature = "research-test-hooks")]
    pub fn research_from_v34_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        use bincode::Options;
        let payload = bytes
            .strip_prefix(b"zkie-independent-proof-v34-isolated-opening-format")
            .ok_or("v34 archive version")?;
        zkie_core::pcs::whir::layout::canonical(|| {
            zkie_core::pcs::whir::deferred::with_current_opening_decoding(|| {
                bincode::DefaultOptions::new()
                    .with_fixint_encoding()
                    .with_limit(8 * 1024 * 1024 * 1024)
                    .reject_trailing_bytes()
                    .deserialize(payload)
                    .map_err(|_| "v34 archive decoding")
            })
        })
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_from_legacy_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        use bincode::Options;
        let payload = bytes
            .strip_prefix(Self::LEGACY_WIRE_PREFIX)
            .ok_or("legacy proof version")?;
        zkie_core::pcs::whir::deferred::with_legacy_opening_decoding(|| {
            bincode::DefaultOptions::new()
                .with_fixint_encoding()
                .with_limit(8 * 1024 * 1024 * 1024)
                .reject_trailing_bytes()
                .deserialize(payload)
                .map_err(|_| "legacy proof decoding")
        })
    }
    /// Disjoint fixed-bincode categories; opaque Graph blobs are decoded by Graph.
    #[cfg(feature = "research-test-hooks")]
    pub fn research_serialization_sizes(
        &self,
        legacy: bool,
    ) -> Result<zkie_core::serialization_audit::Sizes, &'static str> {
        self.research_serialization_sizes_mode(legacy, !legacy)
    }
    #[cfg(feature = "research-test-hooks")]
    pub(super) fn research_serialization_sizes_mode(
        &self,
        legacy: bool,
        metadata: bool,
    ) -> Result<zkie_core::serialization_audit::Sizes, &'static str> {
        use zkie_core::serialization_audit::{measure, with_legacy_receipts};
        let run = || {
            with_legacy_receipts(legacy, || {
                let decode = |bytes: &[u8]| Self::research_graph_sizes(bytes, legacy);
                let mut sizes = if legacy {
                    measure(self, Some(&decode)).map_err(|_| "model byte accounting")?
                } else {
                    let (mut sizes, layouts) = zkie_core::pcs::whir::layout::collect(|| {
                        measure(self, Some(&decode)).map_err(|_| "model byte accounting")
                    })?;
                    sizes.other += bincode::serialized_size(&layouts)
                        .map_err(|_| "dictionary accounting")?
                        + 8;
                    sizes
                };
                sizes.other += if legacy {
                    Self::LEGACY_WIRE_PREFIX.len()
                } else if metadata {
                    Self::WIRE_PREFIX.len()
                } else {
                    b"zkie-independent-proof-v38-configured-range-strategies".len()
                } as u64;
                Ok(sizes)
            })
        };
        if metadata {
            zkie_core::pcs::whir::commitment_archive::scoped(|| {
                zkie_engine::pcs::manifest_archive::scoped(run)
            })
        } else {
            zkie_core::pcs::whir::commitment_archive::canonical(|| {
                zkie_engine::pcs::manifest_archive::canonical(run)
            })
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub(super) fn research_graph_sizes(
        bytes: &[u8],
        legacy: bool,
    ) -> Option<zkie_core::serialization_audit::Sizes> {
        if bytes.len() < 12 {
            return None;
        }
        let version = u32::from_le_bytes(bytes[..4].try_into().ok()?);
        type GraphProof = zkie_graph::plan::runtime::Proof;
        if legacy && (1..=10).contains(&version) {
            GraphProof::research_from_legacy_bytes(bytes)
                .ok()?
                .research_legacy_serialization_sizes()
                .ok()
        } else if !legacy && version == GraphProof::ARCHIVE_VERSION {
            GraphProof::archive_serialization_sizes(bytes).ok()
        } else if !legacy && version == GraphProof::WIRE_VERSION {
            GraphProof::from_bytes(bytes)
                .ok()?
                .serialization_sizes()
                .ok()
        } else {
            None
        }
    }

    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_residual2_skip(&mut self) {
        if let Some(p) = &mut self.block_output {
            p.wrong_skip();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_residual2_branch(&mut self) {
        if let Some(p) = &mut self.block_output {
            p.omit_branch();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_residual2_merge(&mut self) {
        if let Some(p) = &mut self.block_output {
            p.wrong_merge();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_mlp_output(&mut self) {
        self.mlp_output = None;
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_mlp_output_relation(&mut self) {
        if let Some(p) = &mut self.mlp_output {
            p.omit_relation();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_gelu_merge(&mut self) {
        if let Some(p) = &mut self.gelu {
            p.merges.pop();
        }
    }

    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_gelu_index(&mut self) {
        if let Some(p) = &mut self.gelu {
            p.chunks[0].research_wrong_index();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_gelu_rounding(&mut self) {
        if let Some(p) = &mut self.gelu {
            p.chunks[0].research_wrong_rounding();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_gelu(&mut self) {
        self.gelu = None;
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_gelu_chunk(&mut self) {
        if let Some(p) = &mut self.gelu {
            p.chunks.pop();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_mlp(&mut self) {
        self.mlp = None;
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_mlp_relation(&mut self) {
        if let Some(p) = &mut self.mlp {
            p.omit_relation();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_ln2(&mut self) {
        self.ln2 = None;
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_ln2_merge(&mut self) {
        if let Some(p) = &mut self.ln2 {
            p.research_wrong_merge();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_ln2_floor(&mut self) {
        if let Some(p) = &mut self.ln2 {
            p.research_omit_floor();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_ln2_remainder(&mut self) {
        if let Some(p) = &mut self.ln2 {
            p.research_wrong_remainder();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_ln2_input_root(&mut self) {
        if let Some(p) = &mut self.ln2 {
            p.research_wrong_input_root();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_ln2_a(&mut self) {
        if let Some(p) = &mut self.ln2 {
            p.research_wrong_aux("a");
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_ln2_b(&mut self) {
        if let Some(p) = &mut self.ln2 {
            p.research_wrong_aux("b");
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_projection(&mut self) {
        self.projection = None;
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_projection_floor(&mut self) {
        if let Some(p) = &mut self.projection {
            p.research_wrong_floor();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_projection_view(&mut self) {
        if let Some(p) = &mut self.projection {
            p.research_omit_view();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_projection_linear(&mut self) {
        if let Some(p) = &mut self.projection {
            p.research_omit_linear();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_attention(&mut self) {
        self.attention = None;
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_value_range(&mut self) {
        if let Some(p) = &mut self.attention {
            p.research_omit_value_range();
        }
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_p_merge(&mut self) {
        self.inner.research_wrong_merge();
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_p_merge(&mut self) {
        self.inner.research_omit_merge();
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_p_reduction(&mut self) {
        self.inner.research_omit_reduction();
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_score_claim(&mut self) {
        self.inner.research_wrong_score_claim();
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_range_claim(&mut self) {
        self.inner.research_wrong_range_claim();
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_lookup_index(&mut self) {
        self.inner.research_wrong_tail();
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_normalization(&mut self) {
        self.inner.research_omit_normalization_range();
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_bucket(&mut self) {
        self.bucket = 16;
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_publication(&mut self) {
        self.identity[0] ^= 1;
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_c(&mut self) {
        self.inner.research_wrong_c();
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_mask(&mut self) {
        self.inner.research_wrong_mask();
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_exp(&mut self) {
        self.inner.research_wrong_exp();
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_ln1(&mut self) {
        self.inner.research_omit_ln1();
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_score(&mut self) {
        self.inner.research_omit_score();
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_value_view(&mut self) {
        self.inner.research_wrong_value_view();
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_score_opening(&mut self) {
        self.inner.research_wrong_score_opening();
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_score_range(&mut self) {
        self.inner.research_omit_score_range();
    }
}
impl Gpt2Block {
    /// Research-only grouping benchmark of the actual saved forward trace.
    #[cfg(feature = "research-test-hooks")]
    pub fn research_global_stacking(
        &self,
        input: &Input,
        output: &Output,
        w: &Witness,
        c: &Commitments,
        cap: usize,
    ) -> Result<(), &'static str> {
        use zkie_core::{pcs::whir::Scalar, OpeningVerifier};
        let bind = request_binding(input, output, c);
        let cfg = zkie_engine::pcs::PcsConfig {
            max_stacked_variables: cap,
        };
        let pcs = zkie_engine::pcs::PcsEngine::with_config(bind.clone(), cfg)?;
        let scope = pcs.enter();
        let start = std::time::Instant::now();
        self.collect_dynamic(input, w, &bind)?;
        let prepared = start.elapsed().as_secs_f64();
        let start = std::time::Instant::now();
        pcs.seal_registered()?;
        let commit = start.elapsed().as_secs_f64();
        let manifest = pcs.manifest()?;
        let mut statements = Vec::new();
        let start = std::time::Instant::now();
        for group in &manifest {
            for (id, rep) in &group.group.members {
                let b = self
                    .frontend()
                    .score
                    .value_backend()
                    .with_num_variables(rep.variables)
                    .map_err(|_| "benchmark domain")?;
                let (root, data) = pcs.registered_view(id)?;
                let point = vec![Scalar::new(3); rep.variables];
                let mut ctx = b.context();
                b.bind_commitment(&root, &mut ctx)
                    .map_err(|_| "benchmark root")?;
                let (proof, value) = b
                    .open(data, &point, &mut ctx)
                    .map_err(|_| "benchmark open")?;
                statements.push((b, root, point, value, proof));
            }
        }
        drop(scope);
        let (proofs, counts) = pcs.finish_prover()?;
        let opening = start.elapsed().as_secs_f64();
        let verifier = zkie_engine::pcs::PcsEngine::with_config(bind, cfg)?;
        verifier.install_manifest(&manifest)?;
        let scope = verifier.enter();
        for (b, root, point, value, proof) in statements {
            let mut ctx = b.context();
            b.bind_commitment(&root, &mut ctx)
                .map_err(|_| "benchmark bind")?;
            b.verify_opening(&root, &point, &value, &proof, &mut ctx)
                .map_err(|_| "benchmark verify")?;
        }
        drop(scope);
        verifier.finish_verifier(&proofs)?;
        eprintln!("global_component cap={cap} bucket={} prepared={prepared:.9} commit={commit:.9} opening={opening:.9} proof_bytes={} counts={counts:?}",self.bucket,bincode::serialized_size(&proofs).map_err(|_|"benchmark bytes")?);
        for g in manifest {
            eprintln!(
                "global_component_group={} members={:?} shapes={:?}",
                g.group.event,
                g.group
                    .members
                    .iter()
                    .map(|(id, r)| (&id.owner, id.part, r.variables))
                    .collect::<Vec<_>>(),
                g.group.root.shapes()
            );
        }
        Ok(())
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_mlp_output_contract(&self) -> (usize, usize, usize, i64, i128, i128) {
        let c = self.mlp_output.op.config();
        let b = self.mlp_output.op.bounds();
        (
            c.rows,
            c.input_features,
            c.output_features,
            c.input.max,
            b.accumulator_abs,
            b.output_abs,
        )
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_residual_contract(&self) -> (u8, u8, u64, i64, i128) {
        (
            self.residual.input_fraction,
            self.residual.output_fraction,
            self.residual.scale,
            self.residual.output_abs,
            self.projection.op.bounds().output_abs,
        )
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_omit_residual_input(&mut self) {
        self.projection.research_omit_residual_input();
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_ln2_scale(&mut self) {
        self.ln2.rescale.shift ^= 1;
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_residual_scale(&mut self) {
        self.residual.scale ^= 1;
    }
}
