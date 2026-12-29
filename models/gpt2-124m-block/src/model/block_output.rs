//! Final Block composition: configured nearest (ties toward +infinity) conversion and residual add.
//! Mathematical relations and chunk claim mappings are provided by Graph/Core.
use super::{block::Input, mlp};
use zkie_core::{
    pcs::whir::{Backend, GoldilocksSumcheckField, Scalar},
    protocols::{range::signed, tensor::public::evaluate},
    Transcript,
};
use zkie_engine::execution::claims::{self, PolynomialKey};
use zkie_graph::{
    node::{
        data_node::chunk_claim,
        op_node::{
            add::relation::AddNode, linear::proof::OutputClaim, rescale::configured as rescale,
        },
    },
    Claim, NodeId,
};
type C = Claim<Vec<Scalar>, Scalar>;
pub(crate) struct Component {
    pub config: rescale::Config,
    pub bound: i64,
    tokens: usize,
    features: usize,
    columns: usize,
    backend: Backend,
    padding: Vec<i64>,
    timings: std::sync::Mutex<Vec<(&'static str, u128)>>,
}
pub(crate) struct Witness {
    pub projected: Vec<i64>,
    pub rounded: Vec<i64>,
    conversion: rescale::Witness,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct Proof {
    conversion: rescale::Proof,
    merge: claims::Reduction,
    skip_value: Scalar,
    skip_chunks: Vec<Scalar>,
    source_chunks: Vec<Scalar>,
}
impl Component {
    pub fn timings(&self) -> Vec<(&'static str, u128)> {
        self.timings.lock().expect("block timings").clone()
    }
    fn record(&self, name: &'static str, t: std::time::Instant) {
        self.timings
            .lock()
            .expect("block timings")
            .push((name, t.elapsed().as_nanos()));
    }

    pub fn new(
        tokens: usize,
        linear: &mlp::Component,
        target: u8,
        rounding: zkie_core::protocols::division::constant_floor::Rounding,
        range_strategy: zkie_core::protocols::range::strategy::Strategy,
        skip_min: i64,
        skip_max: i64,
        source: &Backend,
    ) -> Result<Self, &'static str> {
        let c = linear.op.config();
        let mut config = rescale::Config::from_source_bound(
            c.output_fraction_bits,
            target,
            linear.op.bounds().output_abs,
            rounding,
        )?;
        config.range_strategy = range_strategy;
        let q = (linear.op.bounds().output_abs + (1i128 << config.shift) - 1) >> config.shift;
        let bound = zkie_graph::node::op_node::add::relation::checked_scaled_bound(
            skip_min, skip_max, q, 1,
        )?;
        let features = c.output_features;
        let backend = source
            .with_num_variables((tokens * features.next_power_of_two()).trailing_zeros() as usize)
            .map_err(|_| "block output backend")?;
        let padding = rescale::compute(linear.padding_row(), config)?
            .quotient()
            .to_vec();
        Ok(Self {
            config,
            bound,
            tokens,
            features,
            columns: linear.output_columns()?,
            backend,
            padding,
            timings: std::sync::Mutex::new(Vec::new()),
        })
    }
    pub fn compute(
        &self,
        x: &Input,
        projected: Vec<i64>,
        valid: usize,
    ) -> Result<(Vec<i64>, Witness), &'static str> {
        if x.0.len() != self.tokens
            || projected.len() != self.tokens * self.features
            || valid == 0
            || valid > self.tokens
        {
            return Err("block output shape");
        }
        let started = std::time::Instant::now();
        let conversion = rescale::compute(&self.padded(&projected), self.config)?;
        let rounded: Vec<i64> = (0..self.tokens)
            .flat_map(|row| {
                conversion.quotient()[row * self.features.next_power_of_two()
                    ..row * self.features.next_power_of_two() + self.features]
                    .iter()
                    .copied()
            })
            .collect();
        self.record("mlp_rescale_inference", started);
        let started = std::time::Instant::now();
        let mut output = vec![0; projected.len()];
        for row in 0..valid {
            if x.0[row].len() != self.features {
                return Err("block skip shape");
            }
            for col in 0..self.features {
                let i = row * self.features + col;
                let y = i128::from(x.0[row][col]) + i128::from(rounded[i]);
                if y.abs() > i128::from(self.bound) {
                    return Err("block output bound");
                }
                output[i] = i64::try_from(y).map_err(|_| "block output overflow")?;
            }
        }
        self.record("residual2_inference", started);
        Ok((
            output,
            Witness {
                projected,
                rounded,
                conversion,
            },
        ))
    }
    fn padded(&self, values: &[i64]) -> Vec<i64> {
        let mut out = vec![0; self.tokens * self.features.next_power_of_two()];
        for row in 0..self.tokens {
            out[row * self.features.next_power_of_two()
                ..row * self.features.next_power_of_two() + self.features]
                .copy_from_slice(&values[row * self.features..(row + 1) * self.features]);
        }
        out
    }
    fn output_claim(
        &self,
        output: &[i64],
        valid: usize,
        binding: &[u8],
    ) -> Result<C, &'static str> {
        if output.len() != self.tokens * self.features
            || valid == 0
            || valid > self.tokens
            || output[valid * self.features..].iter().any(|&x| x != 0)
            || output
                .iter()
                .any(|&x| i128::from(x).abs() > i128::from(self.bound))
        {
            return Err("block public output");
        }
        let mut raw = output.to_vec();
        for row in valid..self.tokens {
            raw[row * self.features..(row + 1) * self.features].copy_from_slice(&self.padding);
        }
        let table = self.padded(&raw);
        let mut ctx = self.backend.context();
        ctx.append(b"block-output-Q12-v1", binding);
        let point: Vec<_> = (0..self.backend.num_variables())
            .map(|_| ctx.challenge(b"output-coordinate"))
            .collect();
        let value = evaluate(&point, |i| signed(table[i]))?;
        Ok(C { point, value })
    }
    pub fn collect_witnesses(&self, w: &Witness, binding: &[u8]) -> Result<(), &'static str> {
        rescale::collect_witnesses(&self.backend, self.config, &w.conversion, binding)
    }
    pub fn prove(
        &self,
        w: &Witness,
        x: &Input,
        output: &[i64],
        valid: usize,
        binding: &[u8],
        node: NodeId,
    ) -> Result<(Proof, Vec<OutputClaim>, Vec<Vec<C>>), &'static str> {
        let _scope = zkie_core::metrics::Scope::new("block-output");
        let rw = &w.conversion;
        let started = std::time::Instant::now();
        let (prepared, range) = rescale::prepare(&self.backend, self.config, rw, binding)?;
        self.record("mlp_rescale_prepare_prove", started);
        let scope = rescale::binding(binding, self.config, &prepared.proof)?;
        let started = std::time::Instant::now();
        let out = self.output_claim(output, valid, &scope)?;
        let skip_flat: Vec<_> = x.0.iter().flatten().copied().collect();
        let skip_table = self.padded(&skip_flat);
        let skip_value = evaluate(&out.point, |i| signed(skip_table[i]))?;
        let skip = C {
            point: out.point.clone(),
            value: skip_value,
        };
        let rounded =
            AddNode::reduce_scaled_public::<GoldilocksSumcheckField>(&out, &skip, &Scalar::new(1))
                .map_err(|_| "residual2 relation")?;
        self.record("residual2_reduce_prove", started);
        let table: Vec<_> = rw.quotient().iter().copied().map(signed).collect();
        let started = std::time::Instant::now();
        let (merged, merge) = claims::prove(
            &self.backend,
            &scope,
            PolynomialKey { node, chunk: 0 },
            &[rounded, range],
            &table,
        )?;
        self.record("mlp_rescale_consumer_merge_prove", started);
        let started = std::time::Instant::now();
        let (proof, source) =
            rescale::prove(&self.backend, self.config, prepared, &merged, binding)?;
        self.record("mlp_rescale_reduce_prove", started);
        let skip_chunks =
            chunk_claim::evaluate(&skip_flat, &skip, self.tokens, self.features, 256)?;
        let source_chunks = chunk_claim::evaluate(
            &w.projected,
            &source,
            self.tokens,
            self.features,
            self.columns,
        )?;
        let (linear, skips) = self.route(&source, &skip, &source_chunks, &skip_chunks)?;
        Ok((
            Proof {
                conversion: proof,
                merge,
                skip_value,
                skip_chunks,
                source_chunks,
            },
            linear,
            skips,
        ))
    }
    fn route(
        &self,
        source: &C,
        skip: &C,
        source_values: &[Scalar],
        skip_values: &[Scalar],
    ) -> Result<(Vec<OutputClaim>, Vec<Vec<C>>), &'static str> {
        let linear = chunk_claim::split(
            source,
            self.tokens,
            self.features,
            self.columns,
            source_values,
        )?
        .into_iter()
        .enumerate()
        .map(|(chunk, c)| OutputClaim {
            chunk,
            point: c.point,
            value: c.value,
        })
        .collect();
        let skips = chunk_claim::split(skip, self.tokens, self.features, 256, skip_values)?
            .into_iter()
            .map(|c| vec![c])
            .collect();
        Ok((linear, skips))
    }
    pub fn verify(
        &self,
        p: &Proof,
        output: &[i64],
        valid: usize,
        binding: &[u8],
        node: NodeId,
    ) -> Result<(Vec<OutputClaim>, Vec<Vec<C>>), &'static str> {
        let _scope = zkie_core::metrics::Scope::new("block-output");
        let started = std::time::Instant::now();
        let range = rescale::verify_ranges(&self.backend, self.config, &p.conversion, binding)?;
        self.record("mlp_rescale_ranges_verify", started);
        let scope = rescale::binding(binding, self.config, &p.conversion.prepared)?;
        let started = std::time::Instant::now();
        let out = self.output_claim(output, valid, &scope)?;
        let skip = C {
            point: out.point.clone(),
            value: p.skip_value,
        };
        let rounded =
            AddNode::reduce_scaled_public::<GoldilocksSumcheckField>(&out, &skip, &Scalar::new(1))
                .map_err(|_| "residual2 relation")?;
        self.record("residual2_reduce_verify", started);
        let started = std::time::Instant::now();
        let merged = claims::verify(
            &self.backend,
            &scope,
            PolynomialKey { node, chunk: 0 },
            &[rounded, range],
            &p.merge,
        )?;
        self.record("mlp_rescale_consumer_merge_verify", started);
        let started = std::time::Instant::now();
        let source = rescale::verify(&self.backend, self.config, &p.conversion, &merged, binding)?;
        self.record("mlp_rescale_reduce_verify", started);
        self.route(&source, &skip, &p.source_chunks, &p.skip_chunks)
    }
}
#[cfg(feature = "research-test-hooks")]
impl Proof {
    pub fn wrong_skip(&mut self) {
        self.skip_value += Scalar::new(1);
    }
    pub fn omit_branch(&mut self) {
        self.skip_chunks.pop();
    }
    pub fn wrong_merge(&mut self) {
        self.merge = claims::Reduction::Direct;
    }
}
