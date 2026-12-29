//! Native nonnegative correction table: GELU(q)=scale*ReLU(q)+C(min(abs(q),cut)).
//! Sign is reused from the authenticated rescale quotient bit tensor.
//! Saturation is an exact bounded disjunction, not a pair of Max relations.
use crate::node::data_node::GraphBoundary;
use zkie_core::protocols::{
    arithmetic::{affine, affine_broadcast as av, pointwise_product as product},
    division::constant_floor as rescale,
    lookup::logup_indexed as lookup,
    multipoint::Evaluation,
    opening::OpeningRole,
    range,
    tensor::{axis_map::AxisMap, projection},
};
use zkie_core::{
    pcs::whir::{Backend, Commitment, ProverData, Scalar},
    Transcript,
};
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Variant {
    ReluEvenCorrectionV3,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Config {
    pub rounding: rescale::Rounding,
    pub range_strategy: range::strategy::Strategy,
    pub variant: Variant,
    pub source_fraction_bits: u8,
    pub input_fraction_bits: u8,
    pub output_fraction_bits: u8,
    pub cutoff: u8,
    pub input_abs_bound: i64,
    pub table_sha256: [u8; 32],
}
impl Config {
    pub fn validate(self) -> Result<(), &'static str> {
        if self.source_fraction_bits <= self.input_fraction_bits
            || self.source_fraction_bits > 40
            || !matches!(self.input_fraction_bits, 10 | 12 | 14)
            || !matches!(self.output_fraction_bits, 12 | 14 | 16)
            || self.output_fraction_bits <= self.input_fraction_bits
            || !matches!(self.cutoff, 4 | 5 | 6 | 8)
            || self.input_abs_bound <= 0
            || self.input_abs_bound >= (1i64 << 54)
        {
            return Err("GELU precision or capacity");
        }
        self.rounding().validate()
    }
    pub fn output_abs_bound(self) -> Result<i64, &'static str> {
        self.validate()?;
        let shift = self.source_fraction_bits - self.input_fraction_bits;
        let q = (i128::from(self.input_abs_bound) + (1i128 << shift) - 1) >> shift;
        let bound = q * i128::from(self.scale())
            + ((i128::from(self.cutoff) + 1) << self.output_fraction_bits);
        i64::try_from(bound).map_err(|_| "GELU output bound")
    }
    pub fn cutoff_integer(self) -> i64 {
        i64::from(self.cutoff) << self.input_fraction_bits
    }
    pub fn entries(self) -> usize {
        (self.cutoff_integer() + 1) as usize
    }
    pub fn table_variables(self) -> usize {
        self.entries().next_power_of_two().trailing_zeros() as usize
    }
    fn rounding(self) -> rescale::Config {
        let shift = self.source_fraction_bits - self.input_fraction_bits;
        let offset = self
            .rounding
            .offset(shift)
            .expect("validated rescale shift");
        let divisor = 1i128 << shift;
        // The enclosing producer authenticates input_abs_bound. Use its integer
        // endpoints, not observed data. Signed offset coding must keep its sign
        // plane at the actual encoded width, including aligned high planes.
        let lo = (-i128::from(self.input_abs_bound) + i128::from(offset)).div_euclid(divisor);
        let hi = (i128::from(self.input_abs_bound) + i128::from(offset)).div_euclid(divisor);
        let mut tight = 1u8;
        while lo < -(1i128 << (tight - 1)) || hi >= (1i128 << (tight - 1)) {
            tight += 1;
        }
        let make = |width: u8| {
            let quotient_min = -(1i64 << (width - 1));
            rescale::Config {
                shift,
                offset,
                numerator_min: quotient_min * (1i64 << shift) - offset,
                numerator_bits: width + shift,
                range_strategy: self.range_strategy,
                quotient_min,
                quotient_bits: width,
            }
        };
        let aligned = make(tight.div_ceil(8) * 8);
        // Generic configurations near field capacity retain the tight layout.
        // Neither layout relaxes the separately authenticated producer bound.
        if aligned.validate().is_ok() {
            aligned
        } else {
            make(tight)
        }
    }
    fn scale(self) -> i64 {
        1i64 << (self.output_fraction_bits - self.input_fraction_bits)
    }
    fn scope(self, binding: &[u8]) -> Result<Vec<u8>, &'static str> {
        self.validate()?;
        if binding.is_empty() {
            return Err("GELU binding");
        }
        let mut b = binding.to_vec();
        b.extend_from_slice(b"tensor-gelu-relu-correction-aligned-range-v3");
        b.extend(bincode::serialize(&self).map_err(|_| "GELU config")?);
        Ok(b)
    }
    pub fn validate_table(self, table: &[i64]) -> Result<(), &'static str> {
        use sha2::{Digest, Sha256};
        self.validate()?;
        let mut hash = Sha256::new();
        for x in table {
            hash.update(x.to_le_bytes());
        }
        if table.len() != self.entries()
            || <[u8; 32]>::from(hash.finalize()) != self.table_sha256
            || table[0] != 0
            || table[table.len() - 1] != 0
            || table.iter().any(|x| {
                x.unsigned_abs() > ((u64::from(self.cutoff) + 1) << self.output_fraction_bits)
            })
        {
            return Err("GELU authenticated table");
        }
        Ok(())
    }
}
pub struct Trace {
    pub output: Vec<i64>,
    rounded: rescale::Witness,
    columns: Vec<Vec<i64>>,
}
#[cfg(feature = "research-test-hooks")]
impl Trace {
    pub fn research_input(&self) -> &[i64] {
        &self.rounded.numerator
    }
}
// Nonnegative bit, ReLU, clipped absolute index, correction, tail difference,
// The absolute tensor and shifted index are affine expressions only.
const SIGN: usize = 0;
const RELU: usize = 1;
const INDEX: usize = 2;
const VALUE: usize = 3;
const DELTA: usize = 4;
pub fn compute(c: Config, input: &[i64], table: &[i64]) -> Result<Trace, &'static str> {
    c.validate_table(table)?;
    if !input.len().is_power_of_two()
        || input
            .iter()
            .any(|x| x.unsigned_abs() > c.input_abs_bound as u64)
    {
        return Err("GELU input bound");
    }
    let rounded = rescale::compute(input, c.rounding())?;
    let mut columns = vec![Vec::with_capacity(input.len()); 5];
    let mut output = Vec::with_capacity(input.len());
    for &q in &rounded.quotient {
        let bit = i64::from(q >= 0);
        let relu = bit * q;
        let a = q.abs();
        let index = a.min(c.cutoff_integer());
        let value = table[index as usize];
        for (col, x) in columns.iter_mut().zip([bit, relu, index, value, a - index]) {
            col.push(x);
        }
        output.push(
            i64::try_from(i128::from(value) + i128::from(relu) * i128::from(c.scale()))
                .map_err(|_| "GELU output overflow")?,
        );
    }
    Ok(Trace {
        output,
        rounded,
        columns,
    })
}
pub struct StaticTable {
    pub root: Commitment,
    pub data: ProverData,
}
pub fn commit_table(b: &Backend, c: Config, t: &[i64]) -> Result<StaticTable, &'static str> {
    commit_table_named(b, c, t, b"standalone-gelu-table")
}
pub fn collect_table(b: &Backend, c: Config, t: &[i64], source: &[u8]) -> Result<(), &'static str> {
    c.validate_table(t)?;
    if b.num_variables() != c.table_variables() {
        return Err("GELU table backend");
    }
    let mut table: Vec<_> = t.iter().copied().map(range::signed).collect();
    table.resize(1usize << b.num_variables(), Scalar::new(0));
    b.register_ready(source, &[table])
        .map_err(|_| "GELU table registration")
}
pub fn commit_table_named(
    b: &Backend,
    c: Config,
    t: &[i64],
    source: &[u8],
) -> Result<StaticTable, &'static str> {
    c.validate_table(t)?;
    if b.num_variables() != c.table_variables() {
        return Err("GELU table backend");
    }
    let mut table: Vec<_> = t.iter().copied().map(range::signed).collect();
    table.resize(1 << b.num_variables(), Scalar::new(0));
    let (root, data) = b
        .commit_published_named(source, &[table])
        .map_err(|_| "GELU table commitment")?
        .remove(0);
    Ok(StaticTable { root, data })
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    rounded: rescale::VirtualRoots,
    rounding: rescale::SharedProof,
    columns: Vec<Commitment>,
    sign: projection::Proof,
    relu: product::Proof,
    links: Vec<affine::Proof>,
    ranges: Vec<range::strategy::Proof>,
    tail: product::VirtualProof,
    lookup: lookup::HeterogeneousProof,
    output: av::Proof,
}
#[cfg(feature = "research-test-hooks")]
impl Proof {
    pub fn research_wrong_index(&mut self) {
        self.links[0].research_shift_value(0, Scalar::new(1));
    }
    pub fn research_wrong_rounding(&mut self) {
        self.relu.research_shift_left_value(Scalar::new(1));
    }
}
fn statements(_c: Config, r: &rescale::VirtualRoots, v: &[Commitment]) -> Vec<affine::Statement> {
    let s = |roots, cs: Vec<i64>, constant| affine::Statement {
        roots,
        coefficients: cs.into_iter().map(range::signed).collect(),
        constant: range::signed(constant),
    };
    vec![s(
        vec![
            v[DELTA].clone(),
            v[RELU].clone(),
            r.quotient.clone(),
            v[INDEX].clone(),
        ],
        vec![1, -2, 1, 1],
        0,
    )]
}
fn zero_claim(
    b: &Backend,
    c: Config,
    roots: &[Commitment],
    binding: &[u8],
) -> Result<Evaluation, &'static str> {
    let mut ctx = b.context();
    ctx.append(b"gelu-saturation-zero-v2", binding);
    ctx.append(b"config", &bincode::serialize(&c).map_err(|_| "config")?);
    for root in roots {
        b.bind_commitment(root, &mut ctx).map_err(|_| "root")?;
    }
    Ok(Evaluation {
        point: (0..b.num_variables())
            .map(|_| ctx.challenge(b"zero-coordinate"))
            .collect(),
        value: Scalar::new(0),
    })
}
fn output_statement<'a>(
    b: &'a Backend,
    c: Config,
    v: &'a [Commitment],
) -> Result<av::Statement<'a>, &'static str> {
    Ok(av::Statement {
        columns: vec![(VALUE, 1), (RELU, c.scale())]
            .into_iter()
            .map(|(i, k)| {
                Ok(av::Column {
                    backend: b,
                    root: &v[i],
                    coefficient: range::signed(k),
                    role: OpeningRole::Dynamic,
                    map: AxisMap::new(b.num_variables(), (0..b.num_variables()).collect())?,
                    zero_axes: vec![],
                })
            })
            .collect::<Result<_, &'static str>>()?,
        constant: Scalar::new(0),
    })
}
fn check(
    c: Config,
    b: &Backend,
    tb: &Backend,
    binding: &[u8],
) -> Result<(Vec<u8>, u8), &'static str> {
    let scope = c.scope(binding)?;
    if tb.num_variables() != c.table_variables() || b.num_variables() > 19 {
        return Err("GELU tensor/table domain");
    }
    Ok((scope, c.table_variables() as u8))
}
fn public_output(output: &[i64], claim: &Evaluation) -> Result<(), &'static str> {
    if output.len() != 1usize << claim.point.len() {
        return Err("GELU output shape");
    }
    let mut a: Vec<_> = output.iter().copied().map(range::signed).collect();
    for &r in &claim.point {
        a = a
            .chunks_exact(2)
            .map(|x| x[0] * (Scalar::new(1) - r) + x[1] * r)
            .collect();
    }
    if a[0] != claim.value {
        return Err("GELU output claim");
    }
    Ok(())
}
fn range_binding(scope: &[u8], index: usize, min: i64, width: u8) -> Result<Vec<u8>, &'static str> {
    bincode::serialize(&(scope, b"gelu-range-v1", index as u64, min, width))
        .map_err(|_| "GELU range binding")
}
fn ranges(c: Config, bits: u8) -> Result<Vec<(usize, i64, u8)>, &'static str> {
    Ok(vec![
        (INDEX, 0, bits),
        (INDEX, c.entries() as i64 - (1i64 << bits), bits),
        (DELTA, 0, c.rounding().quotient_bits),
    ])
}
fn relu_roots(r: &rescale::VirtualRoots, v: &[Commitment]) -> product::Roots {
    product::Roots {
        left: v[SIGN].clone(),
        right: r.quotient.clone(),
        output: v[RELU].clone(),
    }
}
pub fn prove_impl(
    b: &Backend,
    tb: &Backend,
    c: Config,
    t: &[i64],
    table: &StaticTable,
    w: &Trace,
    binding: &[u8],
    downstream: Option<&Evaluation>,
) -> Result<(Proof, Evaluation), &'static str> {
    let _scope = zkie_core::metrics::Scope::new("gelu");
    let (scope, bits) = check(c, b, tb, binding)?;
    c.validate_table(t)?;
    if w.output.len() != 1 << b.num_variables() {
        return Err("GELU trace shape");
    }
    let (rounded, rd) =
        rescale::commit_virtual_named(b, &w.rounded, &witness_source(&scope, b"rounded")?)?;
    let (rounding, input_claim, shared) = rescale::prove_shared_with_strategy(
        &GraphBoundary,
        b,
        c.rounding(),
        c.range_strategy,
        &rounded,
        &rd,
        &w.rounded,
        &scope,
    )?;
    let values: Vec<_> = w
        .columns
        .iter()
        .map(|v| v.iter().copied().map(range::signed).collect())
        .collect();
    let committed = b
        .commit_ready_named(&witness_source(&scope, b"columns")?, &values)
        .map_err(|_| "GELU columns")?;
    let (columns, data): (Vec<_>, Vec<_>) = committed.into_iter().unzip();
    let width = rescale::shared_bit_width(c.rounding(), c.range_strategy)?;
    let sign = range::bit_slice::prove(
        &GraphBoundary,
        b,
        &shared,
        width,
        (width - 1) as usize,
        &columns[SIGN],
        &data[SIGN],
        &scope,
    )?;
    let sign_values =
        range::bit_slice::values(&shared, width, b.num_variables(), (width - 1) as usize)?;
    let relu = {
        let _scope = zkie_core::metrics::Scope::new("relu-product");
        product::prove(
            &GraphBoundary,
            product::Version::Variables(b.num_variables()),
            b,
            &relu_roots(&rounded, &columns),
            &product::Data {
                left: data[SIGN].clone(),
                right: rd.quotient.clone(),
                output: data[RELU].clone(),
            },
            &sign_values,
            &w.rounded
                .quotient
                .iter()
                .copied()
                .map(range::signed)
                .collect::<Vec<_>>(),
        )?
    };
    let ss = statements(c, &rounded, &columns);
    let dd = vec![vec![
        data[DELTA].clone(),
        data[RELU].clone(),
        rd.quotient.clone(),
        data[INDEX].clone(),
    ]];
    let links = ss
        .iter()
        .zip(dd)
        .map(|(s, d)| {
            affine::prove(
                &GraphBoundary,
                affine::Version::Variables(b.num_variables()),
                b,
                s,
                &d,
            )
        })
        .collect::<Result<_, _>>()?;
    let ranges = ranges(c, bits)?
        .into_iter()
        .map(|(i, min, width)| {
            let label = if i == DELTA {
                "tail-difference-range"
            } else if min == 0 {
                "index-lower-range"
            } else {
                "index-upper-range"
            };
            let _scope = zkie_core::metrics::Scope::new(label);
            c.range_strategy.prove(
                &GraphBoundary,
                b,
                &columns[i],
                &data[i],
                &w.columns[i],
                min,
                width,
                &range_binding(&scope, i, min, width)?,
            )
        })
        .collect::<Result<_, _>>()?;
    let tail = {
        let _scope = zkie_core::metrics::Scope::new("saturation-zero");
        product::prove_virtual_right_offset(
            &GraphBoundary,
            b,
            &columns[DELTA],
            &columns[INDEX],
            &data[DELTA],
            &data[INDEX],
            &w.columns[DELTA]
                .iter()
                .copied()
                .map(range::signed)
                .collect::<Vec<_>>(),
            &w.columns[INDEX]
                .iter()
                .copied()
                .map(range::signed)
                .collect::<Vec<_>>(),
            range::signed(-c.cutoff_integer()),
            &zero_claim(b, c, &columns, &scope)?,
            &scope,
        )?
    };
    let mut tv: Vec<_> = t.iter().copied().map(range::signed).collect();
    tv.resize(1 << tb.num_variables(), Scalar::new(0));
    let lookup = {
        let _scope = zkie_core::metrics::Scope::new("native-lookup");
        lookup::prove_heterogeneous(
            &GraphBoundary,
            b,
            tb,
            &lookup::Roots {
                index: columns[INDEX].clone(),
                value: columns[VALUE].clone(),
                table: table.root.clone(),
            },
            &lookup::Data {
                index: data[INDEX].clone(),
                value: data[VALUE].clone(),
                table: table.data.clone(),
            },
            &w.columns[INDEX]
                .iter()
                .map(|&x| x as usize)
                .collect::<Vec<_>>(),
            &w.columns[VALUE]
                .iter()
                .copied()
                .map(range::signed)
                .collect::<Vec<_>>(),
            &tv,
            &scope,
        )?
    };
    let output = if let Some(claim) = downstream {
        av::prove_evaluation(
            &GraphBoundary,
            b,
            &output_statement(b, c, &columns)?,
            &[data[VALUE].clone(), data[RELU].clone()],
            &scope,
            claim,
        )?
    } else {
        let (p, claim) = av::prove_virtual_column(
            &GraphBoundary,
            b,
            &output_statement(b, c, &columns)?,
            &[data[VALUE].clone(), data[RELU].clone()],
            &scope,
            range::signed(-1),
        )?;
        public_output(&w.output, &claim)?;
        p
    };
    Ok((
        Proof {
            rounded,
            rounding,
            columns,
            sign,
            relu,
            links,
            ranges,
            tail,
            lookup,
            output,
        },
        input_claim,
    ))
}
pub fn verify_impl(
    b: &Backend,
    tb: &Backend,
    c: Config,
    table: &Commitment,
    output: &[i64],
    binding: &[u8],
    p: &Proof,
    downstream: Option<&Evaluation>,
) -> Result<Evaluation, &'static str> {
    let _scope = zkie_core::metrics::Scope::new("gelu");
    let (scope, bits) = check(c, b, tb, binding)?;
    if p.columns.len() != 5 || p.links.len() != 1 || p.ranges.len() != 3 {
        return Err("GELU relation count");
    }
    let input = rescale::verify_shared_with_strategy(
        &GraphBoundary,
        b,
        c.rounding(),
        c.range_strategy,
        &p.rounded,
        &p.rounding,
        &scope,
    )?;
    let width = rescale::shared_bit_width(c.rounding(), c.range_strategy)?;
    range::bit_slice::verify(
        &GraphBoundary,
        b,
        p.rounding.quotient_bits(),
        width,
        (width - 1) as usize,
        &p.columns[SIGN],
        &scope,
        &p.sign,
    )?;
    product::verify(
        &GraphBoundary,
        product::Version::Variables(b.num_variables()),
        b,
        &relu_roots(&p.rounded, &p.columns),
        &p.relu,
    )?;
    for (s, p) in statements(c, &p.rounded, &p.columns).iter().zip(&p.links) {
        affine::verify(
            &GraphBoundary,
            affine::Version::Variables(b.num_variables()),
            b,
            s,
            p,
        )?;
    }
    for ((i, min, width), rp) in ranges(c, bits)?.into_iter().zip(&p.ranges) {
        c.range_strategy.verify(
            &GraphBoundary,
            b,
            &p.columns[i],
            min,
            width,
            rp,
            &range_binding(&scope, i, min, width)?,
        )?;
    }
    product::verify_virtual_right_offset(
        &GraphBoundary,
        b,
        &p.columns[DELTA],
        &p.columns[INDEX],
        range::signed(-c.cutoff_integer()),
        &zero_claim(b, c, &p.columns, &scope)?,
        &scope,
        &p.tail,
    )?;
    lookup::verify_heterogeneous(
        &GraphBoundary,
        b,
        tb,
        &lookup::Roots {
            index: p.columns[INDEX].clone(),
            value: p.columns[VALUE].clone(),
            table: table.clone(),
        },
        &p.lookup,
        &scope,
    )?;
    if let Some(claim) = downstream {
        av::verify_evaluation(
            &GraphBoundary,
            b,
            &output_statement(b, c, &p.columns)?,
            &scope,
            claim,
            &p.output,
        )?;
    } else {
        let claim = av::verify_virtual_column(
            &GraphBoundary,
            b,
            &output_statement(b, c, &p.columns)?,
            &p.output,
            &scope,
            range::signed(-1),
        )?;
        public_output(output, &claim)?;
    }
    Ok(input)
}

pub fn prove(
    b: &Backend,
    tb: &Backend,
    c: Config,
    t: &[i64],
    table: &StaticTable,
    w: &Trace,
    binding: &[u8],
) -> Result<(Proof, Evaluation), &'static str> {
    prove_impl(b, tb, c, t, table, w, binding, None)
}
pub fn verify(
    b: &Backend,
    tb: &Backend,
    c: Config,
    table: &Commitment,
    output: &[i64],
    binding: &[u8],
    p: &Proof,
) -> Result<Evaluation, &'static str> {
    verify_impl(b, tb, c, table, output, binding, p, None)
}
#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};
    use zkie_core::pcs::whir::Parameters;
    fn fixture() -> (Config, Vec<i64>) {
        let table: Vec<_> = (0i64..=5120)
            .map(|k| {
                let x = k as f64 / 1024.;
                (4096.
                    * x
                    * 0.5
                    * (1.
                        + ((2. / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh()))
                .round_ties_even() as i64
                    - 4 * k
            })
            .collect();
        let mut h = Sha256::new();
        for v in &table {
            h.update(v.to_le_bytes());
        }
        (
            Config {
                variant: Variant::ReluEvenCorrectionV3,
                rounding: zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,
                source_fraction_bits: 24,
                input_fraction_bits: 10,
                output_fraction_bits: 12,
                cutoff: 5,
                input_abs_bound: 1 << 53,
                range_strategy: range::strategy::Strategy::Bits,
            table_sha256: h.finalize().into(),
            },
            table,
        )
    }
    #[test]
    fn signed_boundaries_and_rounding() {
        let (c, t) = fixture();
        let s = 1i64 << 14;
        let cut = 5i64 << 24;
        let input = vec![
            -cut - 1,
            -cut,
            -cut + 1,
            -s / 2,
            s / 2,
            3 * s / 2,
            cut,
            cut + 1,
        ];
        let w = compute(c, &input, &t).unwrap();
        assert_eq!(w.rounded.quotient[3], 0);
        assert_eq!(w.rounded.quotient[4], 1);
        assert_eq!(w.rounded.quotient[5], 2);
        assert_eq!(w.output[0], 0);
        assert_eq!(w.output[7], 5 << 12);
        let mut bad = c;
        bad.output_fraction_bits = 8;
        assert!(compute(bad, &input, &t).is_err());
        let mut equal = c;
        equal.output_fraction_bits = equal.input_fraction_bits;
        assert!(equal.validate().is_err());
        let mut badt = t.clone();
        badt[1] += 1;
        assert!(compute(c, &input, &badt).is_err());
    }
    #[test]
    fn tensor_lookup_roundtrip_and_rejections() {
        roundtrip(range::strategy::Strategy::Bits);
        roundtrip(range::strategy::Strategy::Chunks16);
    }
    fn roundtrip(strategy: range::strategy::Strategy) {
        let (mut c, t) = fixture();
        c.range_strategy = strategy;
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let tb = b.with_num_variables(c.table_variables()).unwrap();
        let table = commit_table(&tb, c, &t).unwrap();
        let mut x: Vec<_> = (0..256).map(|i| (i as i64 - 128) * (1 << 20)).collect();
        x[..8].copy_from_slice(&[
            -(6 << 24),
            -(5 << 24),
            -8192,
            8192,
            24576,
            5 << 24,
            6 << 24,
            0,
        ]);
        let w = compute(c, &x, &t).unwrap();
        let (mut p, claim) = prove(&b, &tb, c, &t, &table, &w, b"gelu-component-test").unwrap();
        public_output(&x, &claim).unwrap();
        assert_eq!(
            claim,
            verify(
                &b,
                &tb,
                c,
                &table.root,
                &w.output,
                b"gelu-component-test",
                &p
            )
            .unwrap()
        );
        let mut wrong_config = c;
        wrong_config.range_strategy = match strategy {
            range::strategy::Strategy::Bits => range::strategy::Strategy::Chunks16,
            _ => range::strategy::Strategy::Bits,
        };
        assert!(verify(
            &b,
            &tb,
            wrong_config,
            &table.root,
            &w.output,
            b"gelu-component-test",
            &p
        )
        .is_err());
        let mut wrong = w.output.clone();
        wrong[0] += 1;
        assert!(verify(&b, &tb, c, &table.root, &wrong, b"gelu-component-test", &p).is_err());
        assert!(verify(&b, &tb, c, &table.root, &w.output, b"other-request", &p).is_err());
        for column in [SIGN, INDEX, DELTA] {
            let mut bad: Proof = bincode::deserialize(&bincode::serialize(&p).unwrap()).unwrap();
            bad.columns[column] = bad.columns[VALUE].clone();
            assert!(verify(
                &b,
                &tb,
                c,
                &table.root,
                &w.output,
                b"gelu-component-test",
                &bad
            )
            .is_err());
        }
        let link = p.links.pop().unwrap();
        assert!(verify(
            &b,
            &tb,
            c,
            &table.root,
            &w.output,
            b"gelu-component-test",
            &p
        )
        .is_err());
        p.links.push(link);
        let bytes = bincode::serialize(&p).unwrap();
        let p: Proof = bincode::deserialize(&bytes).unwrap();
        verify(
            &b,
            &tb,
            c,
            &table.root,
            &w.output,
            b"gelu-component-test",
            &p,
        )
        .unwrap();
    }
    #[test]
    fn downstream_affine_claim_matches_public_and_rejects_changes() {
        let (c, t) = fixture();
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let tb = b.with_num_variables(c.table_variables()).unwrap();
        let table = commit_table(&tb, c, &t).unwrap();
        let x: Vec<_> = (0..256).map(|i| (i as i64 - 128) * (1 << 20)).collect();
        let w = compute(c, &x, &t).unwrap();
        let point = vec![Scalar::new(7); 8];
        let mut vals: Vec<_> = w.output.iter().copied().map(range::signed).collect();
        for r in &point {
            for i in 0..vals.len() / 2 {
                vals[i] = vals[2 * i] + *r * (vals[2 * i + 1] - vals[2 * i]);
            }
            vals.truncate(vals.len() / 2);
        }
        let claim = Evaluation {
            point,
            value: vals[0],
        };
        let (proof, input) =
            prove_impl(&b, &tb, c, &t, &table, &w, b"downstream-test", Some(&claim)).unwrap();
        assert_eq!(
            input,
            verify_impl(
                &b,
                &tb,
                c,
                &table.root,
                &[],
                b"downstream-test",
                &proof,
                Some(&claim)
            )
            .unwrap()
        );
        public_output(&x, &input).unwrap();
        let mut wrong = claim.clone();
        wrong.value += Scalar::new(1);
        assert!(verify_impl(
            &b,
            &tb,
            c,
            &table.root,
            &[],
            b"downstream-test",
            &proof,
            Some(&wrong)
        )
        .is_err());
        wrong = claim.clone();
        wrong.point[0] += Scalar::new(1);
        assert!(verify_impl(
            &b,
            &tb,
            c,
            &table.root,
            &[],
            b"downstream-test",
            &proof,
            Some(&wrong)
        )
        .is_err());
        assert!(verify_impl(
            &b,
            &tb,
            c,
            &table.root,
            &w.output,
            b"downstream-test",
            &proof,
            None
        )
        .is_err());
        assert!(w
            .output
            .iter()
            .all(|v| v.unsigned_abs() <= c.output_abs_bound().unwrap() as u64));
    }
}

#[cfg(test)]
mod aligned_range_tests {
    use super::*;
    fn config() -> Config {
        Config {
            rounding: rescale::Rounding::NearestTiesPositiveInfinity,
            variant: Variant::ReluEvenCorrectionV3,
            source_fraction_bits: 24,
            input_fraction_bits: 12,
            output_fraction_bits: 14,
            cutoff: 5,
            input_abs_bound: 1_378_585_286_400,
            range_strategy: range::strategy::Strategy::Bits,
            table_sha256: [0; 32],
        }
    }
    #[test]
    fn certified_endpoints_and_sign_encoding_use_all_aligned_bits() {
        let c = config();
        c.validate().unwrap();
        let r = c.rounding();
        assert_eq!(r.quotient_bits, 32);
        assert_eq!(r.quotient_min, -(1i64 << 31));
        let w = rescale::compute(
            &[
                -c.input_abs_bound,
                -2049,
                -2048,
                -1,
                0,
                2047,
                2048,
                c.input_abs_bound,
            ],
            r,
        )
        .unwrap();
        assert_eq!(w.quotient[0], -336568673);
        assert_eq!(*w.quotient.last().unwrap(), 336568673);
        let bits = range::decompose(&w.quotient, r.quotient_min, r.quotient_bits).unwrap();
        for (j, &q) in w.quotient.iter().enumerate() {
            assert_eq!(bits[31][j], Scalar::new(u64::from(q >= 0)));
            // Full 32-bit reconstruction authenticates high planes; none is
            // unused or assigned zero merely because 30 bits cover endpoints.
            let reconstructed = (0..32).fold(Scalar::new(0), |v, i| {
                v + bits[i][j] * Scalar::new(1u64 << i)
            });
            assert_eq!(reconstructed, range::signed(q - r.quotient_min));
        }
        assert!(r.numerator_range_implied().unwrap());
        let mut bigger = c;
        bigger.input_abs_bound = 1i64 << 50;
        bigger.validate().unwrap();
        assert!(bigger.rounding().quotient_bits > r.quotient_bits);
    }
}

fn witness_source(scope: &[u8], role: &[u8]) -> Result<Vec<u8>, &'static str> {
    bincode::serialize(&(b"gelu-native-witness-v1", scope, role))
        .map_err(|_| "GELU witness identity")
}
/// Collect challenge-independent protocol witnesses from the saved integer trace.
/// This performs no proof, sampling, commitment or upstream recomputation.
pub fn collect_witnesses(
    b: &Backend,
    tb: &Backend,
    c: Config,
    w: &Trace,
    binding: &[u8],
) -> Result<(), &'static str> {
    let (scope, bits) = check(c, b, tb, binding)?;
    let source = witness_source(&scope, b"rounded")?;
    let values: Vec<_> = [&w.rounded.quotient, &w.rounded.remainder]
        .into_iter()
        .map(|v| v.iter().copied().map(range::signed).collect())
        .collect();
    b.register_ready(&source, &values)
        .map_err(|_| "GELU rounded preparation")?;
    rescale::register_shared_ranges(
        b,
        c.rounding(),
        c.range_strategy,
        &w.rounded,
        &source,
        &scope,
    )?;
    let source = witness_source(&scope, b"columns")?;
    let values: Vec<_> = w
        .columns
        .iter()
        .map(|v| v.iter().copied().map(range::signed).collect())
        .collect();
    b.register_ready(&source, &values)
        .map_err(|_| "GELU column preparation")?;
    for (i, min, width) in ranges(c, bits)? {
        c.range_strategy.register(
            b,
            &source,
            i as u32,
            &w.columns[i],
            min,
            width,
            &range_binding(&scope, i, min, width)?,
        )?;
    }
    lookup::register_multiplicity(
        b,
        tb,
        &w.columns[INDEX]
            .iter()
            .map(|&x| usize::try_from(x).map_err(|_| "GELU index"))
            .collect::<Result<Vec<_>, _>>()?,
        &scope,
    )
}
