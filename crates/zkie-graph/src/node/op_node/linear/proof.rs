//! Reusable committed matrix and fixed-floor proof component.
//! The caller must authenticate the input and weight roots, their ranges and
//! the bias, bind this instance configuration to the outer DAG, and close the
//! input Claim against its producer. This module alone is not a Model proof.
use super::{matrix, Linear};
use crate::node::op_node::rescale::relation as rescaling;
use zkie_core::pcs::whir::{Backend, Commitment, ProverData, Scalar};
use zkie_core::protocols::division::constant_floor;

struct Layout {
    rows: usize,
    inner: usize,
    columns: usize,
    lanes: usize,
    chunks: usize,
}
impl Linear {
    fn layout(&self, b: &Backend) -> Result<Layout, &'static str> {
        let c = self.config();
        let lanes = 1usize
            .checked_shl(b.num_variables() as u32)
            .ok_or("linear backend")?;
        let rows = c.rows.checked_next_power_of_two().ok_or("linear shape")?;
        let inner = c
            .input_features
            .checked_next_power_of_two()
            .ok_or("linear shape")?;
        let divisor = rows.max(inner);
        if rows.checked_mul(inner).ok_or("linear shape")? > lanes || divisor > lanes {
            return Err("linear backend shape");
        }
        let max_cols = lanes / divisor;
        let wanted = c
            .output_features
            .checked_next_power_of_two()
            .ok_or("linear shape")?;
        let columns = wanted.min(max_cols);
        if columns == 0 || !columns.is_power_of_two() {
            return Err("linear backend shape");
        }
        let chunks = c
            .output_features
            .checked_add(columns - 1)
            .ok_or("linear shape")?
            / columns;
        Ok(Layout {
            rows,
            inner,
            columns,
            lanes,
            chunks,
        })
    }

    fn floor_config(&self) -> Result<rescaling::Config, &'static str> {
        let bounds = self.bounds();
        if bounds.right_shift == 0 || bounds.right_shift > 30 {
            return Err("unsupported floor shift");
        }
        let width = |n: i128| -> Result<u8, &'static str> {
            let n = u128::try_from(n).map_err(|_| "negative bound")?;
            let bits = 129u32.checked_sub(n.leading_zeros()).ok_or("bound")?.max(2);
            if bits > 62 {
                return Err("floor range width");
            }
            Ok(bits as u8)
        };
        let denominator = 1i128 << bounds.right_shift;
        let numerator_bits = width(bounds.accumulator_abs)?;
        let qmax = bounds
            .accumulator_abs
            .checked_add(denominator - 1)
            .ok_or("floor bound")?
            / denominator;
        let quotient_bits = width(qmax)?;
        let cfg = rescaling::Config {
            range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
            offset: 0,
            shift: bounds.right_shift,
            numerator_min: -(1i64 << (numerator_bits - 1)),
            numerator_bits,
            quotient_min: -(1i64 << (quotient_bits - 1)),
            quotient_bits,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

fn signed(v: i64) -> Scalar {
    if v < 0 {
        Scalar::new(0) - Scalar::new(v.unsigned_abs())
    } else {
        Scalar::new(v as u64)
    }
}
fn input_table(
    linear: &Linear,
    layout: &Layout,
    input: &[i64],
) -> Result<Vec<Scalar>, &'static str> {
    let c = linear.config();
    if input.len() != c.rows * c.input_features || input.iter().any(|&x| !c.input.contains(x)) {
        return Err("linear input");
    }
    let mut table = vec![Scalar::new(0); layout.lanes];
    for t in 0..c.rows {
        for k in 0..c.input_features {
            table[k + layout.inner * t] = signed(input[t * c.input_features + k]);
        }
    }
    Ok(table)
}
fn weight_table(
    linear: &Linear,
    layout: &Layout,
    weights: &[i64],
    chunk: usize,
) -> Result<Vec<Scalar>, &'static str> {
    let c = linear.config();
    if weights.len() != c.input_features * c.output_features
        || weights.iter().any(|&x| !c.weight.contains(x))
    {
        return Err("linear weight");
    }
    let mut table = vec![Scalar::new(0); layout.lanes];
    let start = chunk * layout.columns;
    let count = (c.output_features - start).min(layout.columns);
    for j in 0..count {
        for k in 0..c.input_features {
            table[k + layout.inner * j] = signed(weights[k * c.output_features + start + j]);
        }
    }
    Ok(table)
}
fn packed_chunk(
    linear: &Linear,
    layout: &Layout,
    values: &[i64],
    chunk: usize,
) -> Result<Vec<i64>, &'static str> {
    let c = linear.config();
    if values.len() != c.rows * c.output_features {
        return Err("linear output shape");
    }
    let mut table = vec![0; layout.lanes];
    let start = chunk * layout.columns;
    let count = (c.output_features - start).min(layout.columns);
    for t in 0..c.rows {
        for j in 0..count {
            table[j + layout.columns * t] = values[t * c.output_features + start + j];
        }
    }
    Ok(table)
}
pub struct CommittedInput {
    pub root: Commitment,
    table: Vec<Scalar>,
    data: ProverData,
}
pub struct CommittedWeights {
    pub roots: Vec<Commitment>,
    tables: Vec<Vec<Scalar>>,
    data: Vec<ProverData>,
}
#[derive(serde::Serialize, serde::Deserialize)]
struct ChunkProof {
    roots: rescaling::Roots,
    matrix: matrix::Proof,
    floor: rescaling::Proof,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    chunks: Vec<ChunkProof>,
}
impl Proof {
    pub fn to_bytes(&self) -> Result<Vec<u8>, &'static str> {
        bincode::serialize(self).map_err(|_| "linear proof encode")
    }
}
impl Linear {
    pub fn commit_input(&self, b: &Backend, input: &[i64]) -> Result<CommittedInput, &'static str> {
        let layout = self.layout(b)?;
        let table = input_table(self, &layout, input)?;
        let (root, data) = b
            .commit(&table, &mut b.context())
            .map_err(|_| "linear input commit")?;
        Ok(CommittedInput { root, table, data })
    }
    pub fn commit_weights(
        &self,
        b: &Backend,
        weights: &[i64],
    ) -> Result<CommittedWeights, &'static str> {
        self.commit_weights_named(b, weights, b"standalone-linear-weights")
    }
    pub fn collect_static(
        &self,
        b: &Backend,
        weights: &[i64],
        bias: &[i64],
        instance: &[u8],
    ) -> Result<(), &'static str> {
        self.check_static_weights(weights)?;
        self.check_static_bias(bias)?;
        let layout = self.layout(b)?;
        let wt = (0..layout.chunks)
            .map(|i| weight_table(self, &layout, weights, i))
            .collect::<Result<Vec<_>, _>>()?;
        b.register_ready(&[instance, b"/weights"].concat(), &wt)
            .map_err(|_| "static weights registration")?;
        let vars = (layout.columns.trailing_zeros() as usize).max(Backend::minimum_num_variables());
        let bb = b.with_num_variables(vars).map_err(|_| "bias backend")?;
        let bt = (0..layout.chunks)
            .map(|i| {
                let mut t = vec![Scalar::new(0); 1usize << vars];
                let start = i * layout.columns;
                for (j, &v) in bias[start..bias.len().min(start + layout.columns)]
                    .iter()
                    .enumerate()
                {
                    t[j] = signed(v);
                }
                t
            })
            .collect::<Vec<_>>();
        bb.register_ready(&[instance, b"/bias"].concat(), &bt)
            .map_err(|_| "static bias registration")
    }
    pub fn commit_weights_named(
        &self,
        b: &Backend,
        weights: &[i64],
        source: &[u8],
    ) -> Result<CommittedWeights, &'static str> {
        self.check_static_weights(weights)?;
        let layout = self.layout(b)?;
        let (mut roots, mut tables, mut data) = (Vec::new(), Vec::new(), Vec::new());
        let all = (0..layout.chunks)
            .map(|i| weight_table(self, &layout, weights, i))
            .collect::<Result<Vec<_>, _>>()?;
        let ready = b
            .commit_published_named(source, &all)
            .map_err(|_| "linear static weights")?;
        for (table, (root, opening)) in all.into_iter().zip(ready) {
            roots.push(root);
            tables.push(table);
            data.push(opening);
        }
        Ok(CommittedWeights {
            roots,
            tables,
            data,
        })
    }
    /// Proves the intermediate accumulator and floor relation per chunk.
    /// Input/weight roots and their ranges must be bound by the caller.
    pub fn prove_committed(
        &self,
        b: &Backend,
        input: &CommittedInput,
        weights: &CommittedWeights,
        bias: &[i64],
        output: &[i64],
        accumulators: &[i64],
    ) -> Result<Proof, &'static str> {
        let c = self.config();
        let layout = self.layout(b)?;
        let floor = self.floor_config()?;
        if bias.len() != c.output_features
            || bias.iter().any(|&x| !c.bias.contains(x))
            || output.len() != c.rows * c.output_features
            || weights.roots.len() != layout.chunks
            || weights.tables.len() != layout.chunks
            || weights.data.len() != layout.chunks
        {
            return Err("linear proof shape");
        }
        let mut proofs = Vec::new();
        for chunk in 0..layout.chunks {
            let acc = packed_chunk(self, &layout, accumulators, chunk)?;
            let witness = constant_floor::compute(&acc, floor)?;
            let start = chunk * layout.columns;
            let count = (c.output_features - start).min(layout.columns);
            for t in 0..c.rows {
                for j in 0..count {
                    let actual = output[t * c.output_features + start + j]
                        .checked_sub(bias[start + j])
                        .ok_or("linear quotient")?;
                    if actual != witness.quotient[j + layout.columns * t] {
                        return Err("linear output");
                    }
                }
            }
            let (roots, data) = constant_floor::commit(b, &witness)?;
            let statement = matrix::Statement {
                shape: matrix::Shape {
                    rows: layout.rows,
                    inner: layout.inner,
                    columns: layout.columns,
                },
                input: input.root.clone(),
                weight: weights.roots[chunk].clone(),
                output: roots.numerator.clone(),
            };
            let matrix_data = matrix::Data {
                input: input.data.clone(),
                weight: weights.data[chunk].clone(),
                output: data.numerator.clone(),
            };
            let matrix = matrix::prove(
                b,
                &statement,
                &matrix_data,
                &input.table,
                &weights.tables[chunk],
            )?;
            let floor_proof = rescaling::prove(b, floor, &roots, &data, &witness)?;
            proofs.push(ChunkProof {
                roots,
                matrix,
                floor: floor_proof,
            });
        }
        Ok(Proof { chunks: proofs })
    }
    /// The caller authenticates input/weight roots and their legal ranges.
    pub fn verify_committed(
        &self,
        b: &Backend,
        input: &Commitment,
        weights: &[Commitment],
        bias: &[i64],
        output: &[i64],
        proof: &Proof,
    ) -> Result<(), &'static str> {
        let c = self.config();
        let layout = self.layout(b)?;
        let floor = self.floor_config()?;
        if bias.len() != c.output_features
            || bias.iter().any(|&x| !c.bias.contains(x))
            || output.len() != c.rows * c.output_features
            || weights.len() != layout.chunks
            || proof.chunks.len() != layout.chunks
        {
            return Err("linear proof shape");
        }
        for (chunk, p) in proof.chunks.iter().enumerate() {
            let start = chunk * layout.columns;
            let count = (c.output_features - start).min(layout.columns);
            let mut quotient = vec![Scalar::new(0); layout.lanes];
            for t in 0..c.rows {
                for j in 0..count {
                    let value = output[t * c.output_features + start + j]
                        .checked_sub(bias[start + j])
                        .ok_or("linear quotient")?;
                    quotient[j + layout.columns * t] = signed(value);
                }
            }
            let (expected, _) = b
                .commit(&quotient, &mut b.context())
                .map_err(|_| "linear output commit")?;
            if expected != p.roots.quotient {
                return Err("linear output root");
            }
            let statement = matrix::Statement {
                shape: matrix::Shape {
                    rows: layout.rows,
                    inner: layout.inner,
                    columns: layout.columns,
                },
                input: input.clone(),
                weight: weights[chunk].clone(),
                output: p.roots.numerator.clone(),
            };
            matrix::verify(b, &statement, &p.matrix)?;
            rescaling::verify(b, floor, &p.roots, &p.floor)?;
        }
        Ok(())
    }
}

pub struct CommittedBias {
    pub roots: Vec<Commitment>,
    data: Vec<ProverData>,
    values: Vec<i64>,
}
impl CommittedBias {
    /// Prover data for binding an encoded bias to its shared source.
    pub fn opening_data(&self) -> &[ProverData] {
        &self.data
    }
}
impl Linear {
    /// Commit each output-feature bias chunk at its native dimension.
    pub fn commit_bias(&self, b: &Backend, bias: &[i64]) -> Result<CommittedBias, &'static str> {
        self.commit_bias_named(b, bias, b"standalone-linear-bias")
    }
    pub fn commit_bias_named(
        &self,
        b: &Backend,
        bias: &[i64],
        source: &[u8],
    ) -> Result<CommittedBias, &'static str> {
        self.check_static_bias(bias)?;
        let c = self.config();
        let layout = self.layout(b)?;
        if bias.len() != c.output_features || bias.iter().any(|&x| !c.bias.contains(x)) {
            return Err("linear bias");
        }
        let (mut roots, mut data) = (Vec::new(), Vec::new());
        let mut all = Vec::new();
        for chunk in 0..layout.chunks {
            let start = chunk * layout.columns;
            let count = (c.output_features - start).min(layout.columns);
            let vars =
                (layout.columns.trailing_zeros() as usize).max(Backend::minimum_num_variables());
            let mut table = vec![Scalar::new(0); 1usize << vars];
            for j in 0..count {
                table[j] = signed(bias[start + j]);
            }
            all.push(table);
        }
        let vars = (layout.columns.trailing_zeros() as usize).max(Backend::minimum_num_variables());
        let bb = b
            .with_num_variables(vars)
            .map_err(|_| "linear bias backend")?;
        for (root, opening) in bb
            .commit_published_named(source, &all)
            .map_err(|_| "linear bias commit")?
        {
            roots.push(root);
            data.push(opening);
        }
        Ok(CommittedBias {
            roots,
            data,
            values: bias.to_vec(),
        })
    }
}
#[derive(serde::Serialize, serde::Deserialize)]
struct VirtualChunkProof {
    output: Commitment,
    bias: zkie_core::protocols::arithmetic::affine_broadcast::Proof,
    roots: rescaling::Roots,
    matrix: zkie_core::protocols::arithmetic::matrix::virtual_input::Proof,
    floor: rescaling::Proof,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct VirtualProof {
    chunks: Vec<VirtualChunkProof>,
}
type GraphClaim = crate::Claim<Vec<Scalar>, Scalar>;
impl VirtualProof {
    #[cfg(feature = "research-test-hooks")]
    pub fn omit_last_chunk(&mut self) {
        self.chunks.pop();
    }
    pub fn to_bytes(&self) -> Result<Vec<u8>, &'static str> {
        bincode::serialize(self).map_err(|_| "linear proof encode")
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        use bincode::Options;
        bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(8 * 1024 * 1024 * 1024)
            .reject_trailing_bytes()
            .deserialize(bytes)
            .map_err(|_| "linear proof decode")
    }
}
fn virtual_binding(binding: &[u8], chunk: usize) -> Result<Vec<u8>, &'static str> {
    if binding.is_empty() {
        return Err("linear binding");
    }
    let mut result = binding.to_vec();
    result.extend((chunk as u64).to_le_bytes());
    Ok(result)
}
impl Linear {
    /// Prove a projection and return every claim to be closed by its producer.
    /// The caller must bind the weight roots, bias, configuration and request.
    pub fn prove_virtual(
        &self,
        b: &Backend,
        weights: &CommittedWeights,
        bias: &CommittedBias,
        output: &[i64],
        accumulators: &[i64],
        binding: &[u8],
        chunk_bits: usize,
        inputs: &[Vec<Scalar>],
    ) -> Result<(VirtualProof, Vec<Vec<GraphClaim>>), &'static str> {
        use zkie_core::protocols::arithmetic::matrix::virtual_input;
        let c = self.config();
        let bias_values = &bias.values;
        let layout = self.layout(b)?;
        let floor = self.floor_config()?;
        let width = 1usize.checked_shl(chunk_bits as u32).ok_or("input chunk")?;
        if c.rows != layout.rows
            || c.input_features % width != 0
            || inputs.len() != c.input_features / width
            || bias_values.len() != c.output_features
            || bias_values.iter().any(|&x| !c.bias.contains(x))
            || output.len() != c.rows * c.output_features
            || weights.roots.len() != layout.chunks
            || weights.tables.len() != layout.chunks
            || weights.data.len() != layout.chunks
            || bias.roots.len() != layout.chunks
            || bias.data.len() != layout.chunks
        {
            return Err("linear virtual shape");
        }
        let mut proofs = Vec::new();
        let mut claims = vec![Vec::new(); inputs.len()];
        for chunk in 0..layout.chunks {
            let acc = packed_chunk(self, &layout, accumulators, chunk)?;
            let witness = constant_floor::compute(&acc, floor)?;
            let start = chunk * layout.columns;
            let count = (c.output_features - start).min(layout.columns);
            for t in 0..c.rows {
                for j in 0..count {
                    let actual = output[t * c.output_features + start + j]
                        .checked_sub(bias_values[start + j])
                        .ok_or("linear quotient")?;
                    if actual != witness.quotient[j + layout.columns * t] {
                        return Err("linear output");
                    }
                }
            }
            let (roots, data) = constant_floor::commit(b, &witness)?;
            let statement = virtual_input::Statement {
                shape: matrix::Shape {
                    rows: layout.rows,
                    inner: layout.inner,
                    columns: layout.columns,
                },
                chunk_bits,
                chunks: inputs.len(),
                binding: virtual_binding(binding, chunk)?,
                weight: weights.roots[chunk].clone(),
                output: roots.numerator.clone(),
            };
            let matrix_data = virtual_input::Data {
                weight: weights.data[chunk].clone(),
                output: data.numerator.clone(),
            };
            let (matrix, returned) =
                matrix::prove_virtual(b, &statement, &matrix_data, inputs, &weights.tables[chunk])?;
            for (target, claim) in claims.iter_mut().zip(returned) {
                target.push(GraphClaim {
                    point: claim.point,
                    value: claim.value,
                });
            }
            let floor_proof = rescaling::prove(b, floor, &roots, &data, &witness)?;
            let output_table: Vec<_> = packed_chunk(self, &layout, output, chunk)?
                .into_iter()
                .map(signed)
                .collect();
            let (output_root, output_data) = b
                .commit(&output_table, &mut b.context())
                .map_err(|_| "linear output commit")?;
            use zkie_core::protocols::{
                arithmetic::affine_broadcast as affine, opening::OpeningRole,
                tensor::axis_map::AxisMap,
            };
            let bias_backend = b
                .with_num_variables(
                    (layout.columns.trailing_zeros() as usize)
                        .max(Backend::minimum_num_variables()),
                )
                .map_err(|_| "linear bias backend")?;
            let full = AxisMap::new(b.num_variables(), (0..b.num_variables()).collect())?;
            let feature_bits = layout.columns.trailing_zeros() as usize;
            let bias_map = AxisMap::new(b.num_variables(), (0..feature_bits).collect())?
                .with_fixed_zeros(bias_backend.num_variables() - feature_bits)?;
            let active_bits = (layout.rows * layout.columns).trailing_zeros() as usize;
            let zero_axes: Vec<usize> = (active_bits..b.num_variables()).collect();
            let affine = affine::Statement {
                columns: vec![
                    affine::Column {
                        backend: b,
                        root: &output_root,
                        coefficient: Scalar::new(1),
                        role: OpeningRole::Dynamic,
                        map: full.clone(),
                        zero_axes: Vec::new(),
                    },
                    affine::Column {
                        backend: b,
                        root: &roots.quotient,
                        coefficient: Scalar::new(0) - Scalar::new(1),
                        role: OpeningRole::Dynamic,
                        map: full,
                        zero_axes: Vec::new(),
                    },
                    affine::Column {
                        backend: &bias_backend,
                        root: &bias.roots[chunk],
                        coefficient: Scalar::new(0) - Scalar::new(1),
                        role: OpeningRole::Static,
                        map: bias_map,
                        zero_axes,
                    },
                ],
                constant: Scalar::new(0),
            };
            let bias_proof = affine::prove(
                &crate::node::data_node::GraphBoundary,
                b,
                &affine,
                &[output_data, data.quotient.clone(), bias.data[chunk].clone()],
                &virtual_binding(binding, chunk)?,
            )?;
            proofs.push(VirtualChunkProof {
                output: output_root,
                bias: bias_proof,
                roots,
                matrix,
                floor: floor_proof,
            });
        }
        Ok((VirtualProof { chunks: proofs }, claims))
    }
    /// Verify the projection relation and return its unclosed upstream claims.
    pub fn verify_virtual(
        &self,
        b: &Backend,
        weights: &[Commitment],
        bias: &[i64],
        bias_roots: &[Commitment],
        output: &[i64],
        binding: &[u8],
        chunk_bits: usize,
        proof: &VirtualProof,
    ) -> Result<Vec<Vec<GraphClaim>>, &'static str> {
        use zkie_core::protocols::arithmetic::matrix::virtual_input;
        let c = self.config();
        let layout = self.layout(b)?;
        let floor = self.floor_config()?;
        let width = 1usize.checked_shl(chunk_bits as u32).ok_or("input chunk")?;
        if c.rows != layout.rows
            || c.input_features % width != 0
            || bias.len() != c.output_features
            || bias.iter().any(|&x| !c.bias.contains(x))
            || output.len() != c.rows * c.output_features
            || weights.len() != layout.chunks
            || bias_roots.len() != layout.chunks
            || proof.chunks.len() != layout.chunks
        {
            return Err("linear virtual shape");
        }
        let input_chunks = c.input_features / width;
        let mut claims = vec![Vec::new(); input_chunks];
        for (chunk, p) in proof.chunks.iter().enumerate() {
            let output_table: Vec<_> = packed_chunk(self, &layout, output, chunk)?
                .into_iter()
                .map(signed)
                .collect();
            let (expected, _) = b
                .commit(&output_table, &mut b.context())
                .map_err(|_| "linear output commit")?;
            if expected != p.output {
                return Err("linear output root");
            }
            use zkie_core::protocols::{
                arithmetic::affine_broadcast as affine, opening::OpeningRole,
                tensor::axis_map::AxisMap,
            };
            let bias_backend = b
                .with_num_variables(
                    (layout.columns.trailing_zeros() as usize)
                        .max(Backend::minimum_num_variables()),
                )
                .map_err(|_| "linear bias backend")?;
            let full = AxisMap::new(b.num_variables(), (0..b.num_variables()).collect())?;
            let feature_bits = layout.columns.trailing_zeros() as usize;
            let bias_map = AxisMap::new(b.num_variables(), (0..feature_bits).collect())?
                .with_fixed_zeros(bias_backend.num_variables() - feature_bits)?;
            let active_bits = (layout.rows * layout.columns).trailing_zeros() as usize;
            let zero_axes: Vec<usize> = (active_bits..b.num_variables()).collect();
            let affine = affine::Statement {
                columns: vec![
                    affine::Column {
                        backend: b,
                        root: &p.output,
                        coefficient: Scalar::new(1),
                        role: OpeningRole::Dynamic,
                        map: full.clone(),
                        zero_axes: Vec::new(),
                    },
                    affine::Column {
                        backend: b,
                        root: &p.roots.quotient,
                        coefficient: Scalar::new(0) - Scalar::new(1),
                        role: OpeningRole::Dynamic,
                        map: full,
                        zero_axes: Vec::new(),
                    },
                    affine::Column {
                        backend: &bias_backend,
                        root: &bias_roots[chunk],
                        coefficient: Scalar::new(0) - Scalar::new(1),
                        role: OpeningRole::Static,
                        map: bias_map,
                        zero_axes,
                    },
                ],
                constant: Scalar::new(0),
            };
            affine::verify(
                &crate::node::data_node::GraphBoundary,
                b,
                &affine,
                &p.bias,
                &virtual_binding(binding, chunk)?,
            )?;
            let statement = virtual_input::Statement {
                shape: matrix::Shape {
                    rows: layout.rows,
                    inner: layout.inner,
                    columns: layout.columns,
                },
                chunk_bits,
                chunks: input_chunks,
                binding: virtual_binding(binding, chunk)?,
                weight: weights[chunk].clone(),
                output: p.roots.numerator.clone(),
            };
            let returned = matrix::verify_virtual(b, &statement, &p.matrix)?;
            for (target, claim) in claims.iter_mut().zip(returned) {
                target.push(GraphClaim {
                    point: claim.point,
                    value: claim.value,
                });
            }
            rescaling::verify(b, floor, &p.roots, &p.floor)?;
        }
        Ok(claims)
    }
}
#[derive(serde::Serialize, serde::Deserialize)]
struct NaturalChunkProof {
    output: Commitment,
    accumulator: Commitment,
    affine: zkie_core::protocols::arithmetic::affine_broadcast::Proof,
    matrix: zkie_core::protocols::arithmetic::matrix::virtual_input::Proof,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct NaturalVirtualProof {
    chunks: Vec<NaturalChunkProof>,
}
impl NaturalVirtualProof {
    pub fn output_roots(&self) -> Vec<Commitment> {
        self.chunks.iter().map(|c| c.output.clone()).collect()
    }
    pub fn to_bytes(&self) -> Result<Vec<u8>, &'static str> {
        bincode::serialize(self).map_err(|_| "natural linear proof encode")
    }
    #[cfg(feature = "research-test-hooks")]
    pub fn omit_last_chunk(&mut self) {
        self.chunks.pop();
    }
}
impl Linear {
    /// Natural-precision matrix output with a committed, already-scaled bias.
    pub fn prove_natural_virtual(
        &self,
        b: &Backend,
        weights: &CommittedWeights,
        bias: &CommittedBias,
        output: &[i64],
        accumulators: &[i64],
        binding: &[u8],
        chunk_bits: usize,
        inputs: &[Vec<Scalar>],
    ) -> Result<(NaturalVirtualProof, Vec<Vec<GraphClaim>>), &'static str> {
        use zkie_core::protocols::arithmetic::matrix::virtual_input;
        let c = self.config();
        let layout = self.layout(b)?;
        let width = 1usize.checked_shl(chunk_bits as u32).ok_or("input chunk")?;
        if self.bounds().right_shift != 0
            || c.rows != layout.rows
            || c.input_features % width != 0
            || inputs.len() != c.input_features / width
            || bias.values.len() != c.output_features
            || bias.values.iter().any(|&x| !c.bias.contains(x))
            || output.len() != c.rows * c.output_features
            || weights.roots.len() != layout.chunks
            || weights.tables.len() != layout.chunks
            || weights.data.len() != layout.chunks
            || bias.roots.len() != layout.chunks
            || bias.data.len() != layout.chunks
        {
            return Err("natural linear shape or precision");
        }
        let mut proofs = Vec::new();
        let mut claims = vec![Vec::new(); inputs.len()];
        for chunk in 0..layout.chunks {
            let accumulator = packed_chunk(self, &layout, accumulators, chunk)?;
            let start = chunk * layout.columns;
            let count = (c.output_features - start).min(layout.columns);
            for t in 0..c.rows {
                for j in 0..count {
                    let actual = output[t * c.output_features + start + j]
                        .checked_sub(bias.values[start + j])
                        .ok_or("natural output overflow")?;
                    if actual != accumulator[j + layout.columns * t] {
                        return Err("natural output");
                    }
                }
            }
            let acc_table: Vec<_> = accumulator.into_iter().map(signed).collect();
            let (acc_root, acc_data) = b
                .commit(&acc_table, &mut b.context())
                .map_err(|_| "natural accumulator commit")?;
            let statement = virtual_input::Statement {
                shape: matrix::Shape {
                    rows: layout.rows,
                    inner: layout.inner,
                    columns: layout.columns,
                },
                chunk_bits,
                chunks: inputs.len(),
                binding: virtual_binding(binding, chunk)?,
                weight: weights.roots[chunk].clone(),
                output: acc_root.clone(),
            };
            let data = virtual_input::Data {
                weight: weights.data[chunk].clone(),
                output: acc_data.clone(),
            };
            let (matrix, returned) =
                matrix::prove_virtual(b, &statement, &data, inputs, &weights.tables[chunk])?;
            for (target, claim) in claims.iter_mut().zip(returned) {
                target.push(GraphClaim {
                    point: claim.point,
                    value: claim.value,
                });
            }
            let output_table: Vec<_> = packed_chunk(self, &layout, output, chunk)?
                .into_iter()
                .map(signed)
                .collect();
            let (output_root, output_data) = b
                .commit(&output_table, &mut b.context())
                .map_err(|_| "natural output commit")?;
            use zkie_core::protocols::{
                arithmetic::affine_broadcast as affine, opening::OpeningRole,
                tensor::axis_map::AxisMap,
            };
            let bias_backend = b
                .with_num_variables(
                    (layout.columns.trailing_zeros() as usize)
                        .max(Backend::minimum_num_variables()),
                )
                .map_err(|_| "linear bias backend")?;
            let full = AxisMap::new(b.num_variables(), (0..b.num_variables()).collect())?;
            let feature_bits = layout.columns.trailing_zeros() as usize;
            let bias_map = AxisMap::new(b.num_variables(), (0..feature_bits).collect())?
                .with_fixed_zeros(bias_backend.num_variables() - feature_bits)?;
            let active_bits = (layout.rows * layout.columns).trailing_zeros() as usize;
            let zero_axes: Vec<usize> = (active_bits..b.num_variables()).collect();
            let statement = affine::Statement {
                columns: vec![
                    affine::Column {
                        backend: b,
                        root: &output_root,
                        coefficient: Scalar::new(1),
                        role: OpeningRole::Dynamic,
                        map: full.clone(),
                        zero_axes: Vec::new(),
                    },
                    affine::Column {
                        backend: b,
                        root: &acc_root,
                        coefficient: Scalar::new(0) - Scalar::new(1),
                        role: OpeningRole::Dynamic,
                        map: full,
                        zero_axes: Vec::new(),
                    },
                    affine::Column {
                        backend: &bias_backend,
                        root: &bias.roots[chunk],
                        coefficient: Scalar::new(0) - Scalar::new(1),
                        role: OpeningRole::Static,
                        map: bias_map,
                        zero_axes,
                    },
                ],
                constant: Scalar::new(0),
            };
            let affine = affine::prove(
                &crate::node::data_node::GraphBoundary,
                b,
                &statement,
                &[output_data, acc_data, bias.data[chunk].clone()],
                &virtual_binding(binding, chunk)?,
            )?;
            proofs.push(NaturalChunkProof {
                output: output_root,
                accumulator: acc_root,
                affine,
                matrix,
            });
        }
        Ok((NaturalVirtualProof { chunks: proofs }, claims))
    }
    pub fn verify_natural_virtual(
        &self,
        b: &Backend,
        weights: &[Commitment],
        bias: &[i64],
        bias_roots: &[Commitment],
        output: &[i64],
        binding: &[u8],
        chunk_bits: usize,
        proof: &NaturalVirtualProof,
    ) -> Result<Vec<Vec<GraphClaim>>, &'static str> {
        self.verify_natural_virtual_impl(
            b,
            weights,
            bias,
            bias_roots,
            Some(output),
            binding,
            chunk_bits,
            proof,
        )
    }
    /// Verify a committed intermediate output. The caller must bind its roots
    /// to the transcript and close every downstream output claim separately.
    pub fn verify_natural_virtual_private(
        &self,
        b: &Backend,
        weights: &[Commitment],
        bias: &[i64],
        bias_roots: &[Commitment],
        binding: &[u8],
        chunk_bits: usize,
        proof: &NaturalVirtualProof,
    ) -> Result<Vec<Vec<GraphClaim>>, &'static str> {
        self.verify_natural_virtual_impl(
            b, weights, bias, bias_roots, None, binding, chunk_bits, proof,
        )
    }
    fn verify_natural_virtual_impl(
        &self,
        b: &Backend,
        weights: &[Commitment],
        bias: &[i64],
        bias_roots: &[Commitment],
        output: Option<&[i64]>,
        binding: &[u8],
        chunk_bits: usize,
        proof: &NaturalVirtualProof,
    ) -> Result<Vec<Vec<GraphClaim>>, &'static str> {
        use zkie_core::protocols::arithmetic::matrix::virtual_input;
        let c = self.config();
        let layout = self.layout(b)?;
        self.check_static_bias(bias)?;
        if output.is_some_and(|values| {
            values
                .iter()
                .any(|&v| i128::from(v).abs() > self.bounds().output_abs)
        }) {
            return Err("natural linear output range");
        }
        let width = 1usize.checked_shl(chunk_bits as u32).ok_or("input chunk")?;
        if self.bounds().right_shift != 0
            || c.rows != layout.rows
            || c.input_features % width != 0
            || bias.len() != c.output_features
            || bias.iter().any(|&x| !c.bias.contains(x))
            || output.is_some_and(|v| v.len() != c.rows * c.output_features)
            || weights.len() != layout.chunks
            || bias_roots.len() != layout.chunks
            || proof.chunks.len() != layout.chunks
        {
            return Err("natural linear shape or precision");
        }
        let input_chunks = c.input_features / width;
        let mut claims = vec![Vec::new(); input_chunks];
        for (chunk, p) in proof.chunks.iter().enumerate() {
            if let Some(output) = output {
                let output_table: Vec<_> = packed_chunk(self, &layout, output, chunk)?
                    .into_iter()
                    .map(signed)
                    .collect();
                let (expected, _) = b
                    .commit(&output_table, &mut b.context())
                    .map_err(|_| "natural output commit")?;
                if expected != p.output {
                    return Err("natural output root");
                }
            }
            use zkie_core::protocols::{
                arithmetic::affine_broadcast as affine, opening::OpeningRole,
                tensor::axis_map::AxisMap,
            };
            let bias_backend = b
                .with_num_variables(
                    (layout.columns.trailing_zeros() as usize)
                        .max(Backend::minimum_num_variables()),
                )
                .map_err(|_| "linear bias backend")?;
            let full = AxisMap::new(b.num_variables(), (0..b.num_variables()).collect())?;
            let feature_bits = layout.columns.trailing_zeros() as usize;
            let bias_map = AxisMap::new(b.num_variables(), (0..feature_bits).collect())?
                .with_fixed_zeros(bias_backend.num_variables() - feature_bits)?;
            let active_bits = (layout.rows * layout.columns).trailing_zeros() as usize;
            let zero_axes: Vec<usize> = (active_bits..b.num_variables()).collect();
            let statement = affine::Statement {
                columns: vec![
                    affine::Column {
                        backend: b,
                        root: &p.output,
                        coefficient: Scalar::new(1),
                        role: OpeningRole::Dynamic,
                        map: full.clone(),
                        zero_axes: Vec::new(),
                    },
                    affine::Column {
                        backend: b,
                        root: &p.accumulator,
                        coefficient: Scalar::new(0) - Scalar::new(1),
                        role: OpeningRole::Dynamic,
                        map: full,
                        zero_axes: Vec::new(),
                    },
                    affine::Column {
                        backend: &bias_backend,
                        root: &bias_roots[chunk],
                        coefficient: Scalar::new(0) - Scalar::new(1),
                        role: OpeningRole::Static,
                        map: bias_map,
                        zero_axes,
                    },
                ],
                constant: Scalar::new(0),
            };
            affine::verify(
                &crate::node::data_node::GraphBoundary,
                b,
                &statement,
                &p.affine,
                &virtual_binding(binding, chunk)?,
            )?;
            let statement = virtual_input::Statement {
                shape: matrix::Shape {
                    rows: layout.rows,
                    inner: layout.inner,
                    columns: layout.columns,
                },
                chunk_bits,
                chunks: input_chunks,
                binding: virtual_binding(binding, chunk)?,
                weight: weights[chunk].clone(),
                output: p.accumulator.clone(),
            };
            let returned = matrix::verify_virtual(b, &statement, &p.matrix)?;
            for (target, claim) in claims.iter_mut().zip(returned) {
                target.push(GraphClaim {
                    point: claim.point,
                    value: claim.value,
                });
            }
        }
        Ok(claims)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::op_node::linear::{Config, Range};
    use zkie_core::pcs::whir::Parameters;
    #[test]
    fn committed_linear_floor_and_bias() {
        let range = Range { min: -8, max: 8 };
        let linear = Linear::new(Config {
            rows: 2,
            input_features: 3,
            output_features: 2,
            input_fraction_bits: 2,
            weight_fraction_bits: 2,
            output_fraction_bits: 2,
            quality_budget_numerator: 1,
            quality_budget_denominator: 64,
            input: range,
            weight: range,
            bias: range,
        })
        .unwrap();
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let x = [1, -2, 3, -1, 2, -3];
        let w = [3, -1, 2, 4, -1, 2];
        let bias = [1, -1];
        let (y, acc) = linear.compute_with_witness(&x, &w, &bias).unwrap();
        let input = linear.commit_input(&b, &x).unwrap();
        let weights = linear.commit_weights(&b, &w).unwrap();
        let proof = linear
            .prove_committed(&b, &input, &weights, &bias, &y, &acc)
            .unwrap();
        linear
            .verify_committed(&b, &input.root, &weights.roots, &bias, &y, &proof)
            .unwrap();
        let mut wrong = y.clone();
        wrong[0] += 1;
        assert!(linear
            .verify_committed(&b, &input.root, &weights.roots, &bias, &wrong, &proof)
            .is_err());
    }
}

/// One claim on a NaturalVirtualProof output chunk. The caller owns the mapping
/// from a tensor slice to the chunk and supplies the full backend point.
#[derive(Clone, Debug)]
pub struct OutputClaim {
    pub chunk: usize,
    pub point: Vec<Scalar>,
    pub value: Scalar,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct OutputClaimOpenings {
    openings: Vec<zkie_core::pcs::whir::Opening>,
}
impl Linear {
    pub fn prove_natural_output_claims(
        &self,
        b: &Backend,
        output: &[i64],
        proof: &NaturalVirtualProof,
        binding: &[u8],
        claims: &[OutputClaim],
    ) -> Result<OutputClaimOpenings, &'static str> {
        use zkie_core::Transcript;
        if binding.is_empty() {
            return Err("output claim binding");
        }
        let layout = self.layout(b)?;
        if output.len() != self.config().rows * self.config().output_features
            || proof.chunks.len() != layout.chunks
        {
            return Err("output claim shape");
        }
        let mut openings = Vec::with_capacity(claims.len());
        let mut cache = std::collections::BTreeMap::new();
        for (index, claim) in claims.iter().enumerate() {
            let expected = proof.chunks.get(claim.chunk).ok_or("output claim chunk")?;
            if claim.point.len() != b.num_variables() {
                return Err("output claim point");
            }
            if !cache.contains_key(&claim.chunk) {
                let table: Vec<_> = packed_chunk(self, &layout, output, claim.chunk)?
                    .into_iter()
                    .map(signed)
                    .collect();
                let pair = b
                    .commit(&table, &mut b.context())
                    .map_err(|_| "output claim commit")?;
                if pair.0 != expected.output {
                    return Err("output claim root");
                }
                cache.insert(claim.chunk, pair);
            }
            let (root, data) = cache.get(&claim.chunk).ok_or("output claim cache")?;
            let mut ctx = b.context();
            ctx.append(b"zkie-linear-output-claim-v1", binding);
            ctx.append(b"claim-index", &(index as u64).to_le_bytes());
            b.bind_commitment(root, &mut ctx)
                .map_err(|_| "output claim binding")?;
            let (opening, value) = crate::node::data_node::whir_open(
                b,
                crate::DataKind::Dynamic,
                root,
                data.clone(),
                &claim.point,
                &mut ctx,
            )?;
            if value != claim.value {
                return Err("output claim value");
            }
            openings.push(opening);
        }
        Ok(OutputClaimOpenings { openings })
    }
    pub fn verify_natural_output_claims(
        &self,
        b: &Backend,
        proof: &NaturalVirtualProof,
        binding: &[u8],
        claims: &[OutputClaim],
        openings: &OutputClaimOpenings,
    ) -> Result<(), &'static str> {
        use zkie_core::Transcript;
        if binding.is_empty() || claims.len() != openings.openings.len() {
            return Err("output claim shape");
        }
        let layout = self.layout(b)?;
        if proof.chunks.len() != layout.chunks {
            return Err("output claim chunks");
        }
        for (index, (claim, opening)) in claims.iter().zip(&openings.openings).enumerate() {
            let expected = proof.chunks.get(claim.chunk).ok_or("output claim chunk")?;
            if claim.point.len() != b.num_variables() {
                return Err("output claim point");
            }
            let mut ctx = b.context();
            ctx.append(b"zkie-linear-output-claim-v1", binding);
            ctx.append(b"claim-index", &(index as u64).to_le_bytes());
            b.bind_commitment(&expected.output, &mut ctx)
                .map_err(|_| "output claim binding")?;
            crate::node::data_node::whir_verify(
                b,
                crate::DataKind::Dynamic,
                &expected.output,
                &claim.point,
                &claim.value,
                opening,
                &mut ctx,
            )?;
        }
        Ok(())
    }
}

impl Linear {
    /// Deterministic output roots for binding a private intermediate transcript.
    pub fn natural_output_roots(
        &self,
        b: &Backend,
        output: &[i64],
    ) -> Result<Vec<Commitment>, &'static str> {
        let layout = self.layout(b)?;
        if self.bounds().right_shift != 0
            || output.len() != self.config().rows * self.config().output_features
        {
            return Err("natural output shape");
        }
        (0..layout.chunks)
            .map(|chunk| {
                let table: Vec<_> = packed_chunk(self, &layout, output, chunk)?
                    .into_iter()
                    .map(signed)
                    .collect();
                let (root, _) = b
                    .commit(&table, &mut b.context())
                    .map_err(|_| "natural output commit")?;
                Ok(root)
            })
            .collect()
    }
}
#[cfg(feature = "research-test-hooks")]
impl OutputClaimOpenings {
    pub fn omit_last(&mut self) {
        self.openings.pop();
    }
    pub fn swap_first_two(&mut self) {
        if self.openings.len() >= 2 {
            self.openings.swap(0, 1);
        }
    }
}

/// A direct reduction of a claimed natural-precision output to input claims.
/// The caller must authenticate every returned input claim and the static roots.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct DirectClaimProof {
    bias_value: Scalar,
    bias_opening: zkie_core::pcs::whir::Opening,
    matrix: zkie_core::protocols::arithmetic::matrix::virtual_claim::Proof,
}
impl Linear {
    /// Compact table of an output chunk, with no backend padding variables.
    pub fn output_chunk_table(
        &self,
        b: &Backend,
        values: &[i64],
        chunk: usize,
    ) -> Result<Vec<Scalar>, &'static str> {
        let l = self.layout(b)?;
        if chunk >= l.chunks {
            return Err("linear output chunk");
        }
        let length = l.rows.checked_mul(l.columns).ok_or("linear output shape")?;
        let c = self.config();
        if values.len() != c.rows * c.output_features {
            return Err("linear output shape");
        }
        let start = chunk * l.columns;
        let count = (c.output_features - start).min(l.columns);
        let mut table = vec![Scalar::new(0); length];
        for row in 0..c.rows {
            for col in 0..count {
                table[row * l.columns + col] =
                    signed(values[row * c.output_features + start + col]);
            }
        }
        Ok(table)
    }
    /// Derive a public-output evaluation claim at the native row/feature shape.
    /// The caller binds the entire public statement before invoking this method.
    pub fn public_output_claim(
        &self,
        backend: &Backend,
        output: &[i64],
        binding: &[u8],
        chunk: usize,
    ) -> Result<OutputClaim, &'static str> {
        use zkie_core::Transcript;
        if binding.is_empty() {
            return Err("projection claim binding");
        }
        let mut table = self.output_chunk_table(backend, output, chunk)?;
        let mut transcript = backend.context();
        transcript.append(b"zkie-public-linear-output-v1", binding);
        transcript.append(b"chunk", &(chunk as u64).to_le_bytes());
        transcript.append(b"length", &(table.len() as u64).to_le_bytes());
        let point: Vec<Scalar> = (0..table.len().trailing_zeros())
            .map(|_| transcript.challenge(b"output-coordinate"))
            .collect();
        for coordinate in &point {
            for i in 0..table.len() / 2 {
                table[i] = table[2 * i] + *coordinate * (table[2 * i + 1] - table[2 * i]);
            }
            table.truncate(table.len() / 2);
        }
        Ok(OutputClaim {
            chunk,
            point,
            value: table[0],
        })
    }
    pub fn prove_direct_claim(
        &self,
        b: &Backend,
        weights: &CommittedWeights,
        bias: &CommittedBias,
        binding: &[u8],
        chunk_bits: usize,
        inputs: &[Vec<Scalar>],
        claim: &OutputClaim,
    ) -> Result<(DirectClaimProof, Vec<GraphClaim>), &'static str> {
        use zkie_core::protocols::{arithmetic::matrix::virtual_claim as m, opening::OpeningRole};
        let l = self.layout(b)?;
        let c = self.config();
        let width = 1usize.checked_shl(chunk_bits as u32).ok_or("input chunk")?;
        if self.bounds().right_shift != 0
            || c.rows != l.rows
            || c.input_features % width != 0
            || inputs.len() != c.input_features / width
            || claim.chunk >= l.chunks
            || claim.point.len() != (l.rows * l.columns).trailing_zeros() as usize
            || binding.is_empty()
        {
            return Err("linear direct shape");
        }
        use zkie_core::protocols::tensor::{axis_map::AxisMap, broadcast as tensor_broadcast};
        let feature_bits = l.columns.trailing_zeros() as usize;
        let bias_backend = b
            .with_num_variables(feature_bits.max(Backend::minimum_num_variables()))
            .map_err(|_| "bias backend")?;
        let map = AxisMap::new(claim.point.len(), (0..feature_bits).collect())?
            .with_fixed_zeros(bias_backend.num_variables() - feature_bits)?;
        let mut bias_binding = virtual_binding(binding, claim.chunk)?;
        bias_binding.extend_from_slice(b"zkie-linear-direct-native-bias-v2");
        let (bias_value, bias_opening) = tensor_broadcast::prove_native(
            &crate::node::data_node::GraphBoundary,
            &bias_backend,
            OpeningRole::Static,
            &bias.roots[claim.chunk],
            &bias.data[claim.chunk],
            &map,
            &claim.point,
            &bias_binding,
        )?;
        let statement = m::Statement {
            shape: matrix::Shape {
                rows: l.rows,
                inner: l.inner,
                columns: l.columns,
            },
            chunk_bits,
            chunks: inputs.len(),
            binding: virtual_binding(binding, claim.chunk)?,
            weight: weights.roots[claim.chunk].clone(),
            output_point: claim.point.clone(),
            output_value: claim.value - bias_value,
        };
        let data = m::Data {
            weight: weights.data[claim.chunk].clone(),
        };
        let (proof, claims) = m::prove(
            &crate::node::data_node::GraphBoundary,
            b,
            &statement,
            &data,
            inputs,
            &weights.tables[claim.chunk],
        )?;
        Ok((
            DirectClaimProof {
                bias_value,
                bias_opening,
                matrix: proof,
            },
            claims
                .into_iter()
                .map(|x| GraphClaim {
                    point: x.point,
                    value: x.value,
                })
                .collect(),
        ))
    }
    pub fn verify_direct_claim(
        &self,
        b: &Backend,
        weights: &[Commitment],
        bias: &[Commitment],
        binding: &[u8],
        chunk_bits: usize,
        claim: &OutputClaim,
        proof: &DirectClaimProof,
    ) -> Result<Vec<GraphClaim>, &'static str> {
        use zkie_core::protocols::{arithmetic::matrix::virtual_claim as m, opening::OpeningRole};
        let l = self.layout(b)?;
        let c = self.config();
        let width = 1usize.checked_shl(chunk_bits as u32).ok_or("input chunk")?;
        if self.bounds().right_shift != 0
            || c.rows != l.rows
            || c.input_features % width != 0
            || weights.len() != l.chunks
            || bias.len() != l.chunks
            || claim.chunk >= l.chunks
            || claim.point.len() != (l.rows * l.columns).trailing_zeros() as usize
            || binding.is_empty()
        {
            return Err("linear direct shape");
        }
        use zkie_core::protocols::tensor::{axis_map::AxisMap, broadcast as tensor_broadcast};
        let feature_bits = l.columns.trailing_zeros() as usize;
        let bias_backend = b
            .with_num_variables(feature_bits.max(Backend::minimum_num_variables()))
            .map_err(|_| "bias backend")?;
        let map = AxisMap::new(claim.point.len(), (0..feature_bits).collect())?
            .with_fixed_zeros(bias_backend.num_variables() - feature_bits)?;
        let mut bias_binding = virtual_binding(binding, claim.chunk)?;
        bias_binding.extend_from_slice(b"zkie-linear-direct-native-bias-v2");
        tensor_broadcast::verify_native(
            &crate::node::data_node::GraphBoundary,
            &bias_backend,
            OpeningRole::Static,
            &bias[claim.chunk],
            &map,
            &claim.point,
            proof.bias_value,
            &bias_binding,
            &proof.bias_opening,
        )?;
        let statement = m::Statement {
            shape: matrix::Shape {
                rows: l.rows,
                inner: l.inner,
                columns: l.columns,
            },
            chunk_bits,
            chunks: c.input_features / width,
            binding: virtual_binding(binding, claim.chunk)?,
            weight: weights[claim.chunk].clone(),
            output_point: claim.point.clone(),
            output_value: claim.value - proof.bias_value,
        };
        let claims = m::verify(
            &crate::node::data_node::GraphBoundary,
            b,
            &statement,
            &proof.matrix,
        )?;
        Ok(claims
            .into_iter()
            .map(|x| GraphClaim {
                point: x.point,
                value: x.value,
            })
            .collect())
    }
}

#[cfg(test)]
mod direct_tests {
    use super::*;
    use crate::node::op_node::linear::{Config, Range};
    use zkie_core::pcs::whir::Parameters;
    fn eval(mut t: Vec<Scalar>, p: &[Scalar]) -> Scalar {
        for r in p {
            t = t
                .chunks_exact(2)
                .map(|x| x[0] + *r * (x[1] - x[0]))
                .collect();
        }
        t[0]
    }
    #[test]
    fn direct_claim_routes_to_inputs() {
        let range = Range { min: -8, max: 7 };
        let op = Linear::new(Config {
            rows: 2,
            input_features: 4,
            output_features: 4,
            input_fraction_bits: 2,
            weight_fraction_bits: 2,
            output_fraction_bits: 4,
            quality_budget_numerator: 1,
            quality_budget_denominator: 64,
            input: range,
            weight: range,
            bias: range,
        })
        .unwrap();
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let x = vec![1, 2, 3, 4, 4, 3, 2, 1];
        let w: Vec<_> = (0..16).map(|i| (i % 7) as i64 - 3).collect();
        let bias = vec![1, -1, 2, 0];
        let (y, _) = op.compute_with_witness(&x, &w, &bias).unwrap();
        let weights = op.commit_weights(&b, &w).unwrap();
        let biases = op.commit_bias(&b, &bias).unwrap();
        let public = op
            .public_output_claim(&b, &y, b"public request", 0)
            .unwrap();
        assert_eq!(
            public.value,
            eval(op.output_chunk_table(&b, &y, 0).unwrap(), &public.point)
        );
        assert_eq!(op.output_chunk_table(&b, &y, 0).unwrap().len(), 8);
        let other = op.public_output_claim(&b, &y, b"other request", 0).unwrap();
        assert_ne!(public.point, other.point);
        assert!(op.public_output_claim(&b, &y, b"", 0).is_err());
        let point = vec![Scalar::new(2), Scalar::new(3), Scalar::new(4)];
        let claim = OutputClaim {
            chunk: 0,
            value: eval(op.output_chunk_table(&b, &y, 0).unwrap(), &point),
            point,
        };
        let chunks = vec![
            vec![signed(1), signed(2), signed(4), signed(3)],
            vec![signed(3), signed(4), signed(2), signed(1)],
        ];
        let (proof, returns) = op
            .prove_direct_claim(&b, &weights, &biases, b"request", 1, &chunks, &claim)
            .unwrap();
        let got = op
            .verify_direct_claim(
                &b,
                &weights.roots,
                &biases.roots,
                b"request",
                1,
                &claim,
                &proof,
            )
            .unwrap();
        assert_eq!(returns.len(), 2);
        for (i, c) in returns.iter().enumerate() {
            assert_eq!(c.point, got[i].point);
            assert_eq!(c.value, eval(chunks[i].clone(), &c.point));
        }
        let wrong = OutputClaim {
            chunk: 0,
            point: claim.point.clone(),
            value: claim.value + Scalar::new(1),
        };
        assert!(op
            .verify_direct_claim(
                &b,
                &weights.roots,
                &biases.roots,
                b"request",
                1,
                &wrong,
                &proof
            )
            .is_err());
    }
}
#[cfg(feature = "research-test-hooks")]
impl DirectClaimProof {
    pub fn swap_bias_opening(&mut self, other: &mut Self) {
        // Compact openings are identical markers; alter the authenticated
        // evaluation as well to exercise the associated claim and mapping.
        std::mem::swap(&mut self.bias_value, &mut other.bias_value);
        std::mem::swap(&mut self.bias_opening, &mut other.bias_opening);
    }
}
