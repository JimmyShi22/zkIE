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
    pub fn commit(&self) -> Result<Commitments, &'static str> {
        let _scope = zkie_core::metrics::Scope::new("static-gelu-table");
        let c = gelu::commit_table(&self.table_backend, self.config, &self.table)?;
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
    fn internal(&self, x: &[i64], valid: usize) -> Result<Vec<i64>, &'static str> {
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
    pub fn prove(
        &self,
        c: &Commitments,
        w: &Witness,
        output: &[i64],
        valid: usize,
        binding: &[u8],
    ) -> Result<(Proof, Vec<OutputClaim>), &'static str> {
        let internal = self.internal(output, valid)?;
        if w.traces.len() != self.features / self.chunk {
            return Err("GELU trace count");
        }
        let table = gelu::StaticTable {
            root: c.root.clone(),
            data: c.data.clone().ok_or("GELU table data")?,
        };
        let mut chunks = Vec::new();
        let mut claims = Vec::new();
        for (i, t) in w.traces.iter().enumerate() {
            if t.output != self.chunk(&internal, i)? {
                return Err("GELU witness output");
            }
            let (p, q) = gelu::prove(
                &self.backend,
                &self.table_backend,
                self.config,
                &self.table,
                &table,
                t,
                &self.scope(binding, i, valid)?,
            )?;
            chunks.push(p);
            claims.push(OutputClaim {
                chunk: i,
                point: q.point,
                value: q.value,
            });
        }
        Ok((Proof { chunks }, claims))
    }
    pub fn verify(
        &self,
        c: &Commitments,
        output: &[i64],
        valid: usize,
        binding: &[u8],
        p: &Proof,
    ) -> Result<Vec<OutputClaim>, &'static str> {
        let internal = self.internal(output, valid)?;
        if p.chunks.len() != self.features / self.chunk {
            return Err("GELU proof count");
        }
        p.chunks
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let q = gelu::verify(
                    &self.backend,
                    &self.table_backend,
                    self.config,
                    &c.root,
                    &self.chunk(&internal, i)?,
                    &self.scope(binding, i, valid)?,
                    p,
                )?;
                Ok(OutputClaim {
                    chunk: i,
                    point: q.point,
                    value: q.value,
                })
            })
            .collect()
    }
}
