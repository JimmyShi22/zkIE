//! Fixed-bucket publication with compact shared static commitments and
//! explicit links to each graph-specific expanded static representation.
use super::{causal_softmax as soft, Input};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};
use zkie_core::pcs::whir::{Backend, Commitment, Parameters, ProverData, Scalar};
use zkie_graph::node::data_node::repeated;

use crate::config::buckets::{bucket_set, TOKEN_BUCKETS};
use zkie_engine::{
    execution::{
        context::{Context, RequestKey},
        publication::{ModelCommitment, PublishedGraphs, StaticRecord, StaticSetId},
        resources::ExecutionResources,
    },
    Model, ProvingInput,
};
use zkie_graph::node::op_node::causal_softmax::Config;

pub(crate) struct StaticTarget<'a> {
    pub name: String,
    pub root: &'a zkie_core::pcs::whir::Commitment,
    pub data: Option<&'a zkie_core::pcs::whir::ProverData>,
    pub backend: &'a zkie_core::pcs::whir::Backend,
    pub source_variables: usize,
    pub repeat_bits: usize,
}
#[derive(Clone)]
pub struct ModelParameters {
    pub gamma: Vec<i64>,
    pub beta: Vec<i64>,
    pub weights: Vec<i64>,
    pub bias: Vec<i64>,
    pub exp_bits: u8,
    pub table_digest: [u8; 32],
    pub table: Vec<i64>,
    pub security: usize,
    pub pow: usize,
    pub resources: ExecutionResources,
}
impl ModelParameters {
    fn config(&self, tokens: usize) -> Result<Config, &'static str> {
        let tolerance = Config::recommended_tolerance_for_tokens(self.exp_bits, tokens)
            .ok_or("invalid precision")?;
        Ok(Config {
            heads: 12,
            tokens,
            score_fraction_bits: 51,
            exp_fraction_bits: self.exp_bits,
            probability_fraction_bits: 20,
            exp_clip_magnitude: 16,
            normalization_tolerance: tolerance,
            probability_error_budget_q20: Config::required_error_budget_for_tokens(
                self.exp_bits,
                tolerance,
                tokens,
            )
            .ok_or("invalid budget")?,
            output_table_sha256: self.table_digest,
        })
    }
    fn prover(&self, tokens: usize) -> Result<soft::Gpt2CausalSoftmax, &'static str> {
        soft::Gpt2CausalSoftmax::new(
            self.gamma.clone(),
            self.beta.clone(),
            self.weights.clone(),
            self.bias.clone(),
            tokens,
            self.security,
            self.pow,
            self.config(tokens)?,
            self.table.clone(),
            &self.resources,
        )
    }
    fn verifier(
        &self,
        tokens: usize,
        c: &soft::Commitments,
    ) -> Result<soft::Gpt2CausalSoftmax, &'static str> {
        soft::Gpt2CausalSoftmax::verifier(
            self.gamma.clone(),
            self.beta.clone(),
            self.weights.clone(),
            self.bias.clone(),
            tokens,
            self.security,
            self.pow,
            self.config(tokens)?,
            self.table.clone(),
            c.qkv_dag_id(),
            c.score_dag_id(),
            c.dag_id(),
            &self.resources,
        )
    }
}
pub struct PublishedModel {
    models: Vec<soft::Gpt2CausalSoftmax>,
    security: usize,
    pow: usize,
    approved: Option<ModelCommitment>,
    approved_links: Option<[u8; 32]>,
    parameters: ModelParameters,
}
struct SharedSource {
    root: Commitment,
    data: Option<ProverData>,
    variables: usize,
}
impl SharedSource {
    fn public(&self) -> Self {
        Self {
            root: self.root.clone(),
            data: None,
            variables: self.variables,
        }
    }
}
type LinkSet = Vec<Vec<repeated::Proof>>;
pub struct Commitments {
    graphs: Vec<soft::Commitments>,
    manifest: PublishedGraphs,
    sources: BTreeMap<String, SharedSource>,
    links: Arc<LinkSet>,
}
impl Commitments {
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_static_link(&mut self) -> Result<(), &'static str> {
        let bytes = bincode::serialize(self.links.as_ref()).map_err(|_| "static links encode")?;
        let mut links: LinkSet = bincode::deserialize(&bytes).map_err(|_| "static links decode")?;
        links
            .first_mut()
            .and_then(|g| g.first_mut())
            .ok_or("static link missing")?
            .research_wrong_source_value();
        self.links = Arc::new(links);
        Ok(())
    }
    /// Public publication data, without prover-only opening data.
    pub fn to_public_bytes(&self) -> Result<Vec<u8>, &'static str> {
        let graphs = self
            .graphs
            .iter()
            .map(soft::Commitments::encode_public)
            .collect::<Result<Vec<_>, _>>()?;
        let sources: BTreeMap<_, _> = self
            .sources
            .iter()
            .map(|(name, source)| (name.clone(), (source.root.clone(), source.variables)))
            .collect();
        let mut out = b"zkie-published-commitment-v15-1".to_vec();
        out.extend(
            bincode::serialize(&(graphs, sources, self.links.as_ref(), self.identity().0))
                .map_err(|_| "publication encoding")?,
        );
        Ok(out)
    }
    /// Bytes and count of the once-per-publication static expansion links.
    pub fn static_link_statistics(&self) -> Result<(usize, usize), &'static str> {
        let count = self.links.iter().map(Vec::len).sum();
        let bytes =
            bincode::serialized_size(self.links.as_ref()).map_err(|_| "static links size")?;
        Ok((
            count,
            usize::try_from(bytes).map_err(|_| "static links size")?,
        ))
    }
    pub fn identity(&self) -> ModelCommitment {
        self.manifest.identity()
    }
    pub fn public(&self) -> Self {
        Self {
            graphs: self.graphs.iter().map(soft::Commitments::public).collect(),
            manifest: self.manifest.clone(),
            sources: self
                .sources
                .iter()
                .map(|(k, v)| (k.clone(), v.public()))
                .collect(),
            links: self.links.clone(),
        }
    }
}
pub struct Witness {
    bucket: usize,
    inner: Context<soft::Output, soft::Witness>,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    bucket: usize,
    length: usize,
    publication: [u8; 32],
    inner: soft::Proof,
}
impl Proof {
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_bucket(&mut self) {
        self.bucket = 16;
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn research_wrong_publication(&mut self) {
        self.publication[0] ^= 1;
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
    pub fn research_omit_score(&mut self) {
        self.inner.research_omit_score();
    }
    pub fn to_bytes(&self) -> Result<Vec<u8>, &'static str> {
        let mut bytes = b"zkie-published-model-v15-1".to_vec();
        bytes.extend(bincode::serialize(self).map_err(|_| "published proof encoding")?);
        Ok(bytes)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        use bincode::Options;
        let data = bytes
            .strip_prefix(b"zkie-published-model-v15-1")
            .ok_or("published proof version")?;
        bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(8 * 1024 * 1024 * 1024)
            .reject_trailing_bytes()
            .deserialize(data)
            .map_err(|_| "published proof decoding")
    }
}
fn source_backend(p: &ModelParameters, n: usize) -> Result<Backend, &'static str> {
    let mut b = Backend::new(Parameters {
        version: 1,
        num_variables: n,
        security_bits: p.security,
        pow_bits: p.pow,
    })
    .map_err(|_| "shared source backend")?;
    b.set_execution_pool(p.resources.pool());
    Ok(b)
}
fn signed(v: i64) -> Scalar {
    if v >= 0 {
        Scalar::new(v as u64)
    } else {
        Scalar::new(0) - Scalar::new(v.unsigned_abs())
    }
}
fn shared_sources(p: &ModelParameters) -> Result<BTreeMap<String, SharedSource>, &'static str> {
    if p.gamma.len() != 768 || p.beta.len() != 768 || p.bias.len() != 2304 {
        return Err("shared static shape");
    }
    let cfg = crate::config::q12_config();
    let mut values = BTreeMap::new();
    for (name, value) in [
        ("epsilon", cfg.epsilon as i64),
        ("one", 1),
        ("lmin", cfg.l_min as i64),
        ("target", cfg.target as i64),
    ] {
        values.insert(format!("ln-{name}"), vec![value; 256]);
    }
    for (name, v) in [("gamma", &p.gamma), ("beta", &p.beta)] {
        for i in 0..3 {
            values.insert(format!("ln-{name}{i}"), v[i * 256..(i + 1) * 256].to_vec());
        }
    }
    for i in 0..3 {
        let start = i * 1024;
        let end = (start + 1024).min(p.bias.len());
        let mut v = p.bias[start..end]
            .iter()
            .map(|x| x.checked_mul(1 << 12).ok_or("bias scale overflow"))
            .collect::<Result<Vec<_>, _>>()?;
        v.resize(1024, 0);
        values.insert(format!("qkv-bias{i}"), v);
    }
    let b8 = source_backend(p, 8)?;
    let b10 = source_backend(p, 10)?;
    let mut sources = BTreeMap::new();
    for (name, v) in values {
        let b = if v.len() == 256 { &b8 } else { &b10 };
        let table: Vec<_> = v.into_iter().map(signed).collect();
        let (root, data) = b
            .commit(&table, &mut b.context())
            .map_err(|_| "shared source commitment")?;
        sources.insert(
            name,
            SharedSource {
                root,
                data: Some(data),
                variables: b.num_variables(),
            },
        );
    }
    Ok(sources)
}
fn manifest(
    graphs: &[soft::Commitments],
    sources: &BTreeMap<String, SharedSource>,
    security: usize,
    pow: usize,
) -> Result<PublishedGraphs, &'static str> {
    if graphs.len() != TOKEN_BUCKETS.len() || sources.len() != 13 {
        return Err("published static set shape");
    }
    let mut records = Vec::new();
    for (name, source) in sources {
        records.push(StaticRecord {
            name: name.clone(),
            encoding: format!("compact-{}", source.variables).into_bytes(),
            pcs_parameters: format!("security={security};pow={pow}").into_bytes(),
            commitment: bincode::serialize(&source.root).map_err(|_| "shared root encode")?,
        });
    }
    let weights = graphs[0].weight_roots_bytes()?;
    for c in graphs {
        if c.weight_roots_bytes()? != weights {
            return Err("weight roots differ");
        }
    }
    records.push(StaticRecord {
        name: "qkv-weights".into(),
        encoding: b"shared-qkv-v1".to_vec(),
        pcs_parameters: format!("security={security};pow={pow}").into_bytes(),
        commitment: weights,
    });
    let table =
        bincode::serialize(graphs[0].output_table_commitment()).map_err(|_| "table root encode")?;
    if graphs
        .iter()
        .any(|c| c.output_table_commitment() != graphs[0].output_table_commitment())
    {
        return Err("table root differs");
    }
    records.push(StaticRecord {
        name: "exp-table".into(),
        encoding: b"padded-common-v1".to_vec(),
        pcs_parameters: format!("security={security};pow={pow}").into_bytes(),
        commitment: table,
    });
    let entries: Vec<_> = TOKEN_BUCKETS
        .iter()
        .zip(graphs)
        .map(|(&n, c)| (n, c.dag_id()))
        .collect();
    PublishedGraphs::new(
        b"gpt2-block0-prefix-v15",
        StaticSetId::from_records(&records)?,
        bucket_set()?,
        &entries,
        b"select-smallest;valid-prefix;causal-mask-v1;shared-static-links-v1",
    )
}
fn link_binding(id: ModelCommitment, bucket: usize, name: &str) -> Vec<u8> {
    let mut b = id.0.to_vec();
    b.extend_from_slice(&(bucket as u64).to_le_bytes());
    b.extend_from_slice(name.as_bytes());
    b
}
fn links_digest(links: &LinkSet) -> Result<[u8; 32], &'static str> {
    Ok(Sha256::digest(bincode::serialize(links).map_err(|_| "static links encode")?).into())
}
fn static_links(
    models: &[soft::Gpt2CausalSoftmax],
    graphs: &[soft::Commitments],
    sources: &BTreeMap<String, SharedSource>,
    p: &ModelParameters,
    id: ModelCommitment,
    existing: Option<&LinkSet>,
) -> Result<LinkSet, &'static str> {
    if models.len() != graphs.len()
        || models.len() != TOKEN_BUCKETS.len()
        || existing.is_some_and(|l| l.len() != models.len())
    {
        return Err("static link graph count");
    }
    let b8 = source_backend(p, 8)?;
    let b10 = source_backend(p, 10)?;
    let mut all = Vec::new();
    for (i, ((m, c), &bucket)) in models.iter().zip(graphs).zip(TOKEN_BUCKETS).enumerate() {
        let targets = m.expanded_static_targets(c);
        let mut seen = BTreeSet::new();
        let mut group = Vec::new();
        if targets.len() != sources.len() || existing.is_some_and(|l| l[i].len() != targets.len()) {
            return Err("static link coverage");
        }
        for (j, t) in targets.iter().enumerate() {
            if !seen.insert(t.name.clone()) {
                return Err("duplicate static target");
            }
            let src = sources.get(&t.name).ok_or("missing shared source")?;
            if src.variables != t.source_variables {
                return Err("shared source layout");
            }
            let b = match src.variables {
                8 => &b8,
                10 => &b10,
                _ => return Err("shared source variables"),
            };
            let bind = link_binding(id, bucket, &t.name);
            if let Some(links) = existing {
                repeated::verify(
                    b,
                    t.backend,
                    &src.root,
                    t.root,
                    t.repeat_bits,
                    &bind,
                    &links[i][j],
                )?;
            } else {
                group.push(repeated::prove(
                    b,
                    t.backend,
                    &src.root,
                    t.root,
                    src.data.as_ref().ok_or("missing shared source data")?,
                    t.data.ok_or("missing expanded static data")?,
                    t.repeat_bits,
                    &bind,
                )?);
            }
        }
        if seen.len() != sources.len() {
            return Err("static source coverage");
        }
        all.push(group);
    }
    Ok(all)
}
impl PublishedModel {
    pub fn timings(&self, bucket: usize) -> Result<Vec<(&'static str, u128)>, &'static str> {
        let i = TOKEN_BUCKETS
            .iter()
            .position(|&n| n == bucket)
            .ok_or("bucket")?;
        Ok(self.models[i].timings())
    }
    pub fn new(p: &ModelParameters) -> Result<Self, &'static str> {
        Ok(Self {
            models: TOKEN_BUCKETS
                .iter()
                .map(|&n| p.prover(n))
                .collect::<Result<_, _>>()?,
            security: p.security,
            pow: p.pow,
            approved: None,
            approved_links: None,
            parameters: p.clone(),
        })
    }
    /// Load the previously published public commitments without committing weights again.
    pub fn read_public_commitments(
        &self,
        bytes: &[u8],
        expected: ModelCommitment,
    ) -> Result<Commitments, &'static str> {
        use bincode::Options;
        let payload = bytes
            .strip_prefix(b"zkie-published-commitment-v15-1")
            .ok_or("publication version")?;
        let (encoded, sources, links, id): (
            Vec<Vec<u8>>,
            BTreeMap<String, (Commitment, usize)>,
            LinkSet,
            [u8; 32],
        ) = bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(1 << 30)
            .reject_trailing_bytes()
            .deserialize(payload)
            .map_err(|_| "publication decoding")?;
        if encoded.len() != self.models.len() || id != expected.0 {
            return Err("publication identity");
        }
        let graphs = self
            .models
            .iter()
            .zip(encoded)
            .map(|(m, b)| m.decode_public(&b))
            .collect::<Result<Vec<_>, _>>()?;
        let sources = sources
            .into_iter()
            .map(|(name, (root, variables))| {
                (
                    name,
                    SharedSource {
                        root,
                        data: None,
                        variables,
                    },
                )
            })
            .collect();
        let manifest = manifest(&graphs, &sources, self.security, self.pow)?;
        if manifest.identity() != expected || graphs.iter().any(|g| g.publication() != Some(id)) {
            return Err("publication binding");
        }
        Ok(Commitments {
            graphs,
            manifest,
            sources,
            links: Arc::new(links),
        })
    }
    pub fn verifier(
        p: &ModelParameters,
        c: &Commitments,
        expected: ModelCommitment,
    ) -> Result<Self, &'static str> {
        let m = manifest(&c.graphs, &c.sources, p.security, p.pow)?;
        if m.identity() != expected || m != c.manifest {
            return Err("unapproved model publication");
        }
        let models: Vec<soft::Gpt2CausalSoftmax> = TOKEN_BUCKETS
            .iter()
            .zip(&c.graphs)
            .map(|(&n, c)| p.verifier(n, c))
            .collect::<Result<_, _>>()?;
        for (model, graph) in models.iter().zip(&c.graphs) {
            model.check(graph)?;
        }
        static_links(
            &models,
            &c.graphs,
            &c.sources,
            p,
            expected,
            Some(c.links.as_ref()),
        )?;
        Ok(Self {
            models,
            security: p.security,
            pow: p.pow,
            approved: Some(expected),
            approved_links: Some(links_digest(c.links.as_ref())?),
            parameters: p.clone(),
        })
    }
    fn select(&self, input: &Input, c: &Commitments) -> Result<usize, &'static str> {
        let actual = manifest(&c.graphs, &c.sources, self.security, self.pow)?;
        if actual != c.manifest {
            return Err("publication mismatch");
        }
        let (bucket, dag) = actual.select(input.0.len())?;
        let i = TOKEN_BUCKETS
            .iter()
            .position(|&n| n == bucket)
            .ok_or("bucket")?;
        if c.graphs[i].dag_id() != dag || c.graphs[i].publication() != Some(actual.identity().0) {
            return Err("graph publication mismatch");
        }
        Ok(i)
    }
}
impl Model for PublishedModel {
    type Input = Input;
    type Output = soft::Output;
    type Statement = soft::Statement;
    type Witness = Witness;
    type Commitments = Commitments;
    type Proof = Proof;
    type Error = &'static str;
    fn commit(&self) -> Result<Commitments, Self::Error> {
        let table = self
            .models
            .first()
            .ok_or("empty bucket list")?
            .prepare_exp_table()?;
        let weights = self
            .models
            .first()
            .ok_or("empty bucket list")?
            .prepare_weights()?;
        let mut graphs = self
            .models
            .iter()
            .map(|m| m.commit_reusing_table_and_weights(&table, &weights))
            .collect::<Result<Vec<_>, _>>()?;
        let sources = shared_sources(&self.parameters)?;
        let manifest = manifest(&graphs, &sources, self.security, self.pow)?;
        let links = static_links(
            &self.models,
            &graphs,
            &sources,
            &self.parameters,
            manifest.identity(),
            None,
        )?;
        for c in &mut graphs {
            c.set_publication(manifest.identity().0);
        }
        Ok(Commitments {
            graphs,
            manifest,
            sources,
            links: Arc::new(links),
        })
    }
    fn request_key(&self, input: &Input, c: &Commitments) -> Result<RequestKey, Self::Error> {
        let i = self.select(input, c)?;
        let mut key = self.models[i].request_key(input, &c.graphs[i])?;
        key.parameters
            .extend_from_slice(&(TOKEN_BUCKETS[i] as u64).to_le_bytes());
        Ok(key)
    }
    fn mismatched_context_error(&self) -> Option<Self::Error> {
        Some("mismatched request context")
    }
    fn compute(
        &self,
        input: &Input,
        c: &Commitments,
    ) -> Result<(soft::Output, Witness), Self::Error> {
        let i = self.select(input, c)?;
        let inner = self.models[i].inference(input, &c.graphs[i])?;
        let output = inner
            .for_request(&self.models[i].request_key(input, &c.graphs[i])?)
            .ok_or("inner request")?
            .0
            .clone();
        Ok((output, Witness { bucket: i, inner }))
    }
    fn prove_witness(
        &self,
        input: &Input,
        c: &Commitments,
        execution: ProvingInput<'_, soft::Output, Witness>,
    ) -> Result<Proof, Self::Error> {
        let i = self.select(input, c)?;
        let (expected, w) = execution.values();
        if i != w.bucket {
            return Err("witness bucket");
        }
        let (output, inner) = self.models[i].prove(input, &c.graphs[i], Some(&w.inner))?;
        if output != *expected {
            return Err("witness output");
        }
        Ok(Proof {
            bucket: TOKEN_BUCKETS[i],
            length: input.0.len(),
            publication: c.identity().0,
            inner,
        })
    }
    fn verify(&self, s: &soft::Statement, c: &Commitments, p: &Proof) -> Result<(), Self::Error> {
        if self.approved != Some(c.identity())
            || p.publication != c.identity().0
            || self.approved_links != Some(links_digest(c.links.as_ref())?)
        {
            return Err("unapproved publication");
        }
        let i = self.select(&s.input, c)?;
        if p.bucket != TOKEN_BUCKETS[i] || p.length != s.input.0.len() {
            return Err("proof length or bucket");
        }
        self.models[i].verify(s, &c.graphs[i], &p.inner)
    }
}
