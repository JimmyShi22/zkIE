//! GELU instance composition; all arithmetic/proof relations belong to Graph.
use zkie_core::pcs::whir::{Backend, Commitment, ProverData};
use zkie_graph::node::op_node::{gelu::tensor as gelu, linear::proof::OutputClaim};
pub(crate) struct Component {
    pub config: gelu::Config,
    pub table: Vec<i64>,
    backend: Backend,
    table_backend: Backend,
    rows: usize,
    features: usize,
    chunk: usize,
    padding: Vec<i64>,
}
pub(crate) struct Commitments {
    pub root: Commitment,
    pub data: Option<ProverData>,
}
impl Commitments {
    pub fn public(&self) -> Self {
        Self {
            root: self.root.clone(),
            data: None,
        }
    }
}
pub(crate) struct Witness {
    pub traces: Vec<gelu::Trace>,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct Proof {
    pub chunks: Vec<gelu::Proof>,
    pub merges: Vec<zkie_engine::execution::claims::Reduction>,
}
impl Component {
    pub fn new(
        rows: usize,
        features: usize,
        chunk: usize,
        config: gelu::Config,
        table: Vec<i64>,
        padding_input: &[i64],
        source: &Backend,
    ) -> Result<Self, &'static str> {
        config.validate_table(&table)?;
        if !rows.is_power_of_two()
            || !chunk.is_power_of_two()
            || features == 0
            || features % chunk != 0
            || padding_input.len() != features
        {
            return Err("GELU layout");
        }
        let backend = source
            .with_num_variables((rows * chunk).trailing_zeros() as usize)
            .map_err(|_| "GELU backend")?;
        let table_backend = source
            .with_num_variables(config.table_variables())
            .map_err(|_| "GELU table backend")?;
        let mut padded = padding_input.to_vec();
        padded.resize(features.next_power_of_two(), 0);
        let padding = gelu::compute(config, &padded, &table)?.output[..features].to_vec();
        Ok(Self {
            config,
            table,
            backend,
            table_backend,
            rows,
            features,
            chunk,
            padding,
        })
    }
    pub fn padding_row(&self) -> &[i64] {
        &self.padding
    }
    pub fn collect_static(&self) -> Result<(), &'static str> {
        gelu::collect_table(&self.table_backend, self.config, &self.table, b"gelu/table")
    }
    pub fn commit(&self) -> Result<Commitments, &'static str> {
        let _scope = zkie_core::metrics::Scope::new("static-gelu-table");
        let c =
            gelu::commit_table_named(&self.table_backend, self.config, &self.table, b"gelu/table")?;
        Ok(Commitments {
            root: c.root,
            data: Some(c.data),
        })
    }
    pub fn check_static(&self, c: &Commitments) -> Result<(), &'static str> {
        if self.commit()?.root != c.root {
            return Err("GELU table root");
        }
        Ok(())
    }
    fn chunk(&self, x: &[i64], i: usize) -> Result<Vec<i64>, &'static str> {
        zkie_graph::node::op_node::rescale::linked::chunk_values(
            x,
            self.rows,
            self.features,
            self.chunk,
            i,
        )
    }
    fn scope(&self, b: &[u8], i: usize, valid: usize) -> Result<Vec<u8>, &'static str> {
        if b.is_empty() || valid == 0 || valid > self.rows {
            return Err("GELU request");
        }
        let mut v = b.to_vec();
        v.extend_from_slice(b"gelu-feature-chunk-v1");
        for x in [i, valid, self.rows, self.features, self.chunk] {
            v.extend_from_slice(&(x as u64).to_le_bytes());
        }
        Ok(v)
    }
    pub fn internal(&self, x: &[i64], valid: usize) -> Result<Vec<i64>, &'static str> {
        if valid == 0
            || valid > self.rows
            || x.len() != self.rows * self.features
            || x[valid * self.features..].iter().any(|&v| v != 0)
        {
            return Err("GELU public padding");
        }
        let mut x = x.to_vec();
        for row in x[valid * self.features..].chunks_exact_mut(self.features) {
            row.copy_from_slice(&self.padding);
        }
        Ok(x)
    }
    pub fn compute(
        &self,
        input: &[i64],
        valid: usize,
    ) -> Result<(Vec<i64>, Witness), &'static str> {
        if valid == 0 || valid > self.rows {
            return Err("GELU valid length");
        }
        let mut output = vec![0; self.rows * self.features];
        let mut traces = Vec::new();
        for i in 0..self.features / self.chunk {
            let t = gelu::compute(self.config, &self.chunk(input, i)?, &self.table)?;
            for r in 0..valid {
                output
                    [r * self.features + i * self.chunk..r * self.features + (i + 1) * self.chunk]
                    .copy_from_slice(&t.output[r * self.chunk..(r + 1) * self.chunk]);
            }
            traces.push(t);
        }
        Ok((output, Witness { traces }))
    }

    pub fn collect_witnesses(
        &self,
        w: &Witness,
        valid: usize,
        binding: &[u8],
    ) -> Result<(), &'static str> {
        if w.traces.len() != self.features / self.chunk {
            return Err("GELU trace chunks");
        }
        for (i, trace) in w.traces.iter().enumerate() {
            gelu::collect_witnesses(
                &self.backend,
                &self.table_backend,
                self.config,
                trace,
                &self.scope(binding, i, valid)?,
            )?;
        }
        Ok(())
    }
    pub fn prove_claims(
        &self,
        c: &Commitments,
        w: &Witness,
        external: &[Vec<
            zkie_graph::Claim<Vec<zkie_core::pcs::whir::Scalar>, zkie_core::pcs::whir::Scalar>,
        >],
        valid: usize,
        binding: &[u8],
        node: zkie_graph::NodeId,
    ) -> Result<(Proof, Vec<OutputClaim>), &'static str> {
        if w.traces.len() != self.features / self.chunk || external.len() != w.traces.len() {
            return Err("GELU claim shape");
        }
        let table = gelu::StaticTable {
            root: c.root.clone(),
            data: c.data.clone().ok_or("GELU table data")?,
        };
        let mut chunks = Vec::new();
        let mut claims = Vec::new();
        let mut merges = Vec::new();
        for (i, t) in w.traces.iter().enumerate() {
            let scope = self.scope(binding, i, valid)?;
            let values: Vec<_> = t
                .output
                .iter()
                .copied()
                .map(zkie_core::protocols::range::signed)
                .collect();
            let (q, m) = zkie_engine::execution::claims::prove(
                &self.backend,
                &scope,
                zkie_engine::execution::claims::PolynomialKey { node, chunk: i },
                &external[i],
                &values,
            )?;
            let e = zkie_core::protocols::multipoint::Evaluation {
                point: q.point,
                value: q.value,
            };
            let (p, input) = gelu::prove_impl(
                &self.backend,
                &self.table_backend,
                self.config,
                &self.table,
                &table,
                t,
                &scope,
                Some(&e),
            )?;
            chunks.push(p);
            merges.push(m);
            claims.push(OutputClaim {
                chunk: i,
                point: input.point,
                value: input.value,
            });
        }
        Ok((Proof { chunks, merges }, claims))
    }
    pub fn verify_claims(
        &self,
        c: &Commitments,
        external: &[Vec<
            zkie_graph::Claim<Vec<zkie_core::pcs::whir::Scalar>, zkie_core::pcs::whir::Scalar>,
        >],
        valid: usize,
        binding: &[u8],
        p: &Proof,
        node: zkie_graph::NodeId,
    ) -> Result<Vec<OutputClaim>, &'static str> {
        if p.chunks.len() != self.features / self.chunk
            || p.merges.len() != p.chunks.len()
            || external.len() != p.chunks.len()
        {
            return Err("GELU proof claim shape");
        }
        p.chunks
            .iter()
            .enumerate()
            .map(|(i, piece)| {
                let scope = self.scope(binding, i, valid)?;
                let q = zkie_engine::execution::claims::verify(
                    &self.backend,
                    &scope,
                    zkie_engine::execution::claims::PolynomialKey { node, chunk: i },
                    &external[i],
                    &p.merges[i],
                )?;
                let e = zkie_core::protocols::multipoint::Evaluation {
                    point: q.point,
                    value: q.value,
                };
                let input = gelu::verify_impl(
                    &self.backend,
                    &self.table_backend,
                    self.config,
                    &c.root,
                    &[],
                    &scope,
                    piece,
                    Some(&e),
                )?;
                Ok(OutputClaim {
                    chunk: i,
                    point: input.point,
                    value: input.value,
                })
            })
            .collect()
    }
}
