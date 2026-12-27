//! Configurable signed-table GELU with constrained identity/zero tails.
//! Static table approval defines the activation; no floating computation occurs here.
use crate::node::data_node::GraphBoundary;
use zkie_core::pcs::whir::{Backend, Commitment, ProverData, Scalar};
use zkie_core::protocols::{
    arithmetic::{affine, affine_broadcast as av, bounded_max as max},
    division::nearest_even as rne,
    lookup::logup_indexed as lookup,
    multipoint::Evaluation,
    opening::OpeningRole,
    range,
    tensor::axis_map::AxisMap,
};
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Config {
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
            || self.output_fraction_bits < self.input_fraction_bits
            || !matches!(self.cutoff, 4 | 5 | 6 | 8)
            || self.input_abs_bound <= 0
            || self.input_abs_bound >= (1i64 << 54)
        {
            return Err("GELU precision or capacity");
        }
        self.rounding().validate()
    }
    pub fn cutoff_integer(self) -> i64 {
        i64::from(self.cutoff) << self.input_fraction_bits
    }
    pub fn entries(self) -> usize {
        (2 * self.cutoff_integer() + 1) as usize
    }
    pub fn table_variables(self) -> usize {
        self.entries().next_power_of_two().trailing_zeros() as usize
    }
    fn rounding(self) -> rne::Config {
        rne::Config {
            shift: self.source_fraction_bits - self.input_fraction_bits,
            input_bits: 54,
        }
    }
    fn max_config(self) -> max::Config {
        max::Config {
            bits: 56 - (self.source_fraction_bits - self.input_fraction_bits),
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
        b.extend_from_slice(b"tensor-gelu-signed-table-v1");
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
            || table[self.cutoff_integer() as usize] != 0
            || table[table.len() - 1] != (i64::from(self.cutoff) << self.output_fraction_bits)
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
    rounded: rne::Witness,
    lower: max::Witness,
    upper: max::Witness,
    index: Vec<i64>,
    value: Vec<i64>,
}
pub fn compute(c: Config, input: &[i64], table: &[i64]) -> Result<Trace, &'static str> {
    c.validate_table(table)?;
    if !input.len().is_power_of_two()
        || input
            .iter()
            .any(|x| x.unsigned_abs() > c.input_abs_bound as u64)
    {
        return Err("GELU input bound");
    }
    let rounded = rne::compute(input, c.rounding())?;
    let shifted: Vec<_> = rounded.columns[rne::ROUNDED]
        .iter()
        .map(|q| q + c.cutoff_integer())
        .collect();
    let zeros = vec![0; input.len()];
    let lower = max::compute(&shifted, &zeros, c.max_config())?;
    let shifted: Vec<_> = lower.columns[max::OUTPUT]
        .iter()
        .map(|q| q - 2 * c.cutoff_integer())
        .collect();
    let upper = max::compute(&shifted, &zeros, c.max_config())?;
    let index: Vec<_> = lower.columns[max::OUTPUT]
        .iter()
        .zip(&upper.columns[max::OUTPUT])
        .map(|(u, v)| u - v)
        .collect();
    if index.iter().any(|&i| i < 0 || i as usize >= table.len()) {
        return Err("GELU table index");
    }
    let value: Vec<_> = index.iter().map(|&i| table[i as usize]).collect();
    let output = value
        .iter()
        .zip(&upper.columns[max::OUTPUT])
        .map(|(&t, &v)| {
            i64::try_from(i128::from(t) + i128::from(v) * i128::from(c.scale()))
                .map_err(|_| "GELU output overflow")
        })
        .collect::<Result<_, _>>()?;
    Ok(Trace {
        output,
        rounded,
        lower,
        upper,
        index,
        value,
    })
}
pub struct StaticTable {
    pub root: Commitment,
    pub data: ProverData,
}
pub fn commit_table(b: &Backend, c: Config, t: &[i64]) -> Result<StaticTable, &'static str> {
    c.validate_table(t)?;
    if b.num_variables() != c.table_variables() {
        return Err("GELU table backend");
    }
    let mut table: Vec<_> = t.iter().copied().map(range::signed).collect();
    table.resize(1 << b.num_variables(), Scalar::new(0));
    let (root, data) = b
        .commit(&table, &mut b.context())
        .map_err(|_| "GELU table commitment")?;
    Ok(StaticTable { root, data })
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    rounded: rne::Roots,
    rounding: rne::Proof,
    lower: max::PublicConstantRoots,
    lower_proof: max::PublicConstantProof,
    upper: max::PublicConstantRoots,
    upper_proof: max::PublicConstantProof,
    index: Commitment,
    value: Commitment,
    links: Vec<affine::Proof>,
    low: range::Proof,
    high: range::Proof,
    lookup: lookup::HeterogeneousProof,
    output: av::Proof,
}
#[cfg(feature = "research-test-hooks")]
impl Proof {
    pub fn research_wrong_index(&mut self) {
        self.links[2].research_shift_value(0, Scalar::new(1));
    }
    pub fn research_wrong_rounding(&mut self) {
        self.links[0].research_shift_value(1, Scalar::new(1));
    }
}
fn statements(
    c: Config,
    r: &rne::Roots,
    l: &max::PublicConstantRoots,
    u: &max::PublicConstantRoots,
    i: &Commitment,
) -> Result<Vec<affine::Statement>, &'static str> {
    let s = |roots, cs: Vec<i64>, constant| affine::Statement {
        roots,
        coefficients: cs.into_iter().map(range::signed).collect(),
        constant: range::signed(constant),
    };
    Ok(vec![
        s(
            vec![
                l.column(max::LEFT)?.clone(),
                r.columns[rne::ROUNDED].clone(),
            ],
            vec![1, -1],
            -c.cutoff_integer(),
        ),
        s(
            vec![u.column(max::LEFT)?.clone(), l.column(max::OUTPUT)?.clone()],
            vec![1, -1],
            2 * c.cutoff_integer(),
        ),
        s(
            vec![
                i.clone(),
                l.column(max::OUTPUT)?.clone(),
                u.column(max::OUTPUT)?.clone(),
            ],
            vec![1, -1, 1],
            0,
        ),
    ])
}
fn output_statement<'a>(
    b: &'a Backend,
    c: Config,
    v: &'a Commitment,
    u: &'a max::PublicConstantRoots,
) -> Result<av::Statement<'a>, &'static str> {
    Ok(av::Statement {
        columns: vec![(v, 1), (u.column(max::OUTPUT)?, c.scale())]
            .into_iter()
            .map(|(root, k)| {
                Ok(av::Column {
                    backend: b,
                    root,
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
    if tb.num_variables() != c.table_variables() {
        return Err("GELU table domain");
    }
    let bits = c.entries().next_power_of_two().trailing_zeros() as u8;
    if b.num_variables() > 24 {
        return Err("GELU tensor domain");
    }
    Ok((scope, bits))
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
pub fn prove(
    b: &Backend,
    tb: &Backend,
    c: Config,
    t: &[i64],
    table: &StaticTable,
    w: &Trace,
    binding: &[u8],
) -> Result<(Proof, Evaluation), &'static str> {
    let _scope = zkie_core::metrics::Scope::new("gelu");
    let (scope, bits) = check(c, b, tb, binding)?;
    c.validate_table(t)?;
    if w.output.len() != 1usize << b.num_variables() {
        return Err("GELU trace shape");
    }
    let (rounded, rd) = rne::commit_witness(b, &w.rounded)?;
    let (rounding, input_claim) = rne::prove(
        &GraphBoundary,
        b,
        &rounded,
        &rd,
        &w.rounded,
        c.rounding(),
        &scope,
    )?;
    let (lower, ld) = max::commit_public_constant(b, &w.lower, c.max_config(), 0)?;
    let lower_proof =
        max::prove_public_constant(&GraphBoundary, b, c.max_config(), 0, &lower, &ld, &w.lower)?;
    let (upper, ud) = max::commit_public_constant(b, &w.upper, c.max_config(), 0)?;
    let upper_proof =
        max::prove_public_constant(&GraphBoundary, b, c.max_config(), 0, &upper, &ud, &w.upper)?;
    let commit = |v: &[i64]| {
        b.commit(
            &v.iter().copied().map(range::signed).collect::<Vec<_>>(),
            &mut b.context(),
        )
        .map_err(|_| "GELU column commitment")
    };
    let (index, id) = commit(&w.index)?;
    let (value, vd) = commit(&w.value)?;
    let ss = statements(c, &rounded, &lower, &upper, &index)?;
    let dd = vec![
        vec![
            ld.column(max::LEFT)?.clone(),
            rd.columns[rne::ROUNDED].clone(),
        ],
        vec![
            ud.column(max::LEFT)?.clone(),
            ld.column(max::OUTPUT)?.clone(),
        ],
        vec![
            id.clone(),
            ld.column(max::OUTPUT)?.clone(),
            ud.column(max::OUTPUT)?.clone(),
        ],
    ];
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
    let low = range::prove(&GraphBoundary, b, &index, id.clone(), &w.index, 0, bits)?;
    let high = range::prove(
        &GraphBoundary,
        b,
        &index,
        id.clone(),
        &w.index,
        c.entries() as i64 - (1i64 << bits),
        bits,
    )?;
    let roots = lookup::Roots {
        index: index.clone(),
        value: value.clone(),
        table: table.root.clone(),
    };
    let data = lookup::Data {
        index: id,
        value: vd.clone(),
        table: table.data.clone(),
    };
    let indices: Vec<_> = w.index.iter().map(|&v| v as usize).collect();
    let values: Vec<_> = w.value.iter().copied().map(range::signed).collect();
    let mut tv: Vec<_> = t.iter().copied().map(range::signed).collect();
    tv.resize(1 << tb.num_variables(), Scalar::new(0));
    let lookup = lookup::prove_heterogeneous(
        &GraphBoundary,
        b,
        tb,
        &roots,
        &data,
        &indices,
        &values,
        &tv,
        &scope,
    )?;
    let (output, claim) = av::prove_virtual_column(
        &GraphBoundary,
        b,
        &output_statement(b, c, &value, &upper)?,
        &[vd, ud.column(max::OUTPUT)?.clone()],
        &scope,
        range::signed(-1),
    )?;
    public_output(&w.output, &claim)?;
    Ok((
        Proof {
            rounded,
            rounding,
            lower,
            lower_proof,
            upper,
            upper_proof,
            index,
            value,
            links,
            low,
            high,
            lookup,
            output,
        },
        input_claim,
    ))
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
    let _scope = zkie_core::metrics::Scope::new("gelu");
    let (scope, bits) = check(c, b, tb, binding)?;
    let input_claim = rne::verify(
        &GraphBoundary,
        b,
        &p.rounded,
        c.rounding(),
        &p.rounding,
        &scope,
    )?;
    max::verify_public_constant(
        &GraphBoundary,
        b,
        c.max_config(),
        0,
        &p.lower,
        &p.lower_proof,
    )?;
    max::verify_public_constant(
        &GraphBoundary,
        b,
        c.max_config(),
        0,
        &p.upper,
        &p.upper_proof,
    )?;
    let ss = statements(c, &p.rounded, &p.lower, &p.upper, &p.index)?;
    if ss.len() != p.links.len() {
        return Err("GELU relation count");
    }
    for (s, p) in ss.iter().zip(&p.links) {
        affine::verify(
            &GraphBoundary,
            affine::Version::Variables(b.num_variables()),
            b,
            s,
            p,
        )?;
    }
    range::verify(&GraphBoundary, b, &p.index, 0, bits, &p.low)?;
    range::verify(
        &GraphBoundary,
        b,
        &p.index,
        c.entries() as i64 - (1i64 << bits),
        bits,
        &p.high,
    )?;
    lookup::verify_heterogeneous(
        &GraphBoundary,
        b,
        tb,
        &lookup::Roots {
            index: p.index.clone(),
            value: p.value.clone(),
            table: table.clone(),
        },
        &p.lookup,
        &scope,
    )?;
    let claim = av::verify_virtual_column(
        &GraphBoundary,
        b,
        &output_statement(b, c, &p.value, &p.upper)?,
        &p.output,
        &scope,
        range::signed(-1),
    )?;
    public_output(output, &claim)?;
    Ok(input_claim)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};
    use zkie_core::pcs::whir::Parameters;
    fn fixture() -> (Config, Vec<i64>) {
        let table: Vec<_> = (-5120i64..=5120)
            .map(|k| {
                let x = k as f64 / 1024.;
                (4096.
                    * x
                    * 0.5
                    * (1.
                        + ((2. / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh()))
                .round_ties_even() as i64
            })
            .collect();
        let mut h = Sha256::new();
        for v in &table {
            h.update(v.to_le_bytes());
        }
        (
            Config {
                source_fraction_bits: 24,
                input_fraction_bits: 10,
                output_fraction_bits: 12,
                cutoff: 5,
                input_abs_bound: 1 << 53,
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
        assert_eq!(w.rounded.columns[rne::ROUNDED][3], 0);
        assert_eq!(w.rounded.columns[rne::ROUNDED][4], 0);
        assert_eq!(w.rounded.columns[rne::ROUNDED][5], 2);
        assert_eq!(w.output[0], 0);
        assert_eq!(w.output[7], 5 << 12);
        let mut bad = c;
        bad.output_fraction_bits = 8;
        assert!(compute(bad, &input, &t).is_err());
        let mut badt = t.clone();
        badt[1] += 1;
        assert!(compute(c, &input, &badt).is_err());
    }
    #[test]
    fn tensor_lookup_roundtrip_and_rejections() {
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
        let mut wrong = w.output.clone();
        wrong[0] += 1;
        assert!(verify(&b, &tb, c, &table.root, &wrong, b"gelu-component-test", &p).is_err());
        assert!(verify(&b, &tb, c, &table.root, &w.output, b"other-request", &p).is_err());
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
}
