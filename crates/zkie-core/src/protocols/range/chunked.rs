//! Fixed-width range chunks composed from existing tagged LogUp GKR and affine
//! reconstruction. The optional top bit range is retained for downstream bit reuse.
use super::{self as range, SharedBitWitness};
use crate::{
    pcs::whir::{Backend, Commitment, Context, Opening, ProverData, Scalar},
    protocols::{
        arithmetic::{affine, affine_broadcast as av},
        lookup::logup_indexed as lookup,
        multipoint::Evaluation,
        opening::{OpeningBoundary, OpeningRole},
        tensor::axis_map::AxisMap,
    },
};
#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct Config {
    pub minimum: i64,
    pub width: u8,
    pub chunk_bits: u8,
    pub retain_top_bits: bool,
}
impl Config {
    pub fn parts(self) -> Result<Vec<(u8, u8)>, &'static str> {
        range::checked_bounds(self.minimum, self.width)?;
        if ![8, 12, 16].contains(&self.chunk_bits) {
            return Err("chunk range configuration");
        }
        Ok((0..self.width)
            .step_by(self.chunk_bits as usize)
            .map(|s| (s, self.chunk_bits.min(self.width - s)))
            .collect())
    }
    pub fn top_width(self) -> Result<u8, &'static str> {
        Ok(self.parts()?.last().ok_or("empty chunks")?.1)
    }
}
#[derive(serde::Serialize, serde::Deserialize)]
enum PartProof {
    Lookup {
        flag: Commitment,
        proof: lookup::TaggedProof,
    },
    Bits(range::Proof),
}
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "zkie_range")]
pub struct Proof {
    table: Commitment,
    roots: Vec<Commitment>,
    parts: Vec<PartProof>,
    reconstruction: Reconstruction,
}
#[derive(serde::Serialize, serde::Deserialize)]
enum Reconstruction {
    Committed(affine::Proof),
    Virtual(av::Proof),
}
impl Proof {
    pub fn top_bits(&self) -> Result<&range::Proof, &'static str> {
        match self.parts.last() {
            Some(PartProof::Bits(p)) => Ok(p),
            _ => Err("missing top bits"),
        }
    }
}
fn scope(c: Config, binding: &[u8]) -> Result<Vec<u8>, &'static str> {
    c.parts()?;
    if binding.is_empty() {
        return Err("chunk range binding");
    }
    bincode::serialize(&(b"chunk-range-gkr-v1", c, binding)).map_err(|_| "chunk binding")
}
fn source(bind: &[u8], part: usize) -> Result<Vec<u8>, &'static str> {
    bincode::serialize(&(b"chunk-range-column-v1", bind, part)).map_err(|_| "chunk source")
}
fn table(b: &Backend, c: Config) -> Result<(Backend, Vec<u8>, Vec<Scalar>), &'static str> {
    let tb = b
        .with_num_variables(c.chunk_bits as usize)
        .map_err(|_| "chunk table backend")?;
    let source = bincode::serialize(&(b"public-identity-range-table-v1", c.chunk_bits))
        .map_err(|_| "table source")?;
    let values = (0..1usize << c.chunk_bits)
        .map(|i| Scalar::new(i as u64))
        .collect();
    Ok((tb, source, values))
}
fn values(c: Config, x: &[i64], shift: u8, width: u8) -> Result<Vec<i64>, &'static str> {
    range::check_values(x, c.minimum, c.width)?;
    let mask = (1i128 << width) - 1;
    Ok(x.iter()
        .map(|v| (((i128::from(*v) - i128::from(c.minimum)) >> shift) & mask) as i64)
        .collect())
}
fn fields(x: &[i64]) -> Vec<Scalar> {
    x.iter().copied().map(range::signed).collect()
}
fn flags(x: &[i64], width: u8) -> Vec<Scalar> {
    x.iter()
        .map(|v| Scalar::new(u64::from(*v == (1i64 << width) - 1)))
        .collect()
}
/// The table is public i -> i. Keep the existing PCS opening and additionally
/// check its returned evaluation against the verifier-computed linear polynomial.
struct IdentityTable<'a, B> {
    inner: &'a B,
    root: &'a Commitment,
}
impl<B: OpeningBoundary> OpeningBoundary for IdentityTable<'_, B> {
    fn open(
        &self,
        b: &Backend,
        role: OpeningRole,
        r: &Commitment,
        d: ProverData,
        p: &Vec<Scalar>,
        c: &mut Context,
    ) -> Result<(Opening, Scalar), &'static str> {
        self.inner.open(b, role, r, d, p, c)
    }
    fn verify(
        &self,
        b: &Backend,
        role: OpeningRole,
        r: &Commitment,
        p: &Vec<Scalar>,
        v: &Scalar,
        o: &Opening,
        c: &mut Context,
    ) -> Result<(), &'static str> {
        if r == self.root {
            let expected = p
                .iter()
                .enumerate()
                .fold(Scalar::new(0), |a, (i, x)| a + *x * Scalar::new(1u64 << i));
            if *v != expected {
                return Err("public range table evaluation");
            }
        }
        self.inner.verify(b, role, r, p, v, o, c)
    }
}
pub fn register(b: &Backend, c: Config, x: &[i64], binding: &[u8]) -> Result<(), &'static str> {
    if x.len() != 1usize << b.num_variables() {
        return Err("chunk range shape");
    }
    let bind = scope(c, binding)?;
    let parts = c.parts()?;
    let (tb, ts, tv) = table(b, c)?;
    tb.register_ready(&ts, &[tv])
        .map_err(|_| "range table registration")?;
    for (i, (shift, width)) in parts.iter().copied().enumerate() {
        let v = values(c, x, shift, width)?;
        let src = source(&bind, i)?;
        if c.retain_top_bits && i + 1 == parts.len() {
            b.register_ready(&src, &[fields(&v)])
                .map_err(|_| "chunk registration")?;
            range::register_prepared_bits(b, &src, 0, &v, 0, width)?;
        } else {
            b.register_ready(&src, &[fields(&v), flags(&v, width)])
                .map_err(|_| "chunk registration")?;
            lookup::register_multiplicity(
                b,
                &tb,
                &v.iter().map(|v| *v as usize).collect::<Vec<_>>(),
                &src,
            )?;
        }
    }
    Ok(())
}
fn statement(
    c: Config,
    input: &Commitment,
    roots: &[Commitment],
) -> Result<affine::Statement, &'static str> {
    let parts = c.parts()?;
    if roots.len() != parts.len() {
        return Err("chunk reconstruction shape");
    }
    let mut rs = vec![input.clone()];
    rs.extend_from_slice(roots);
    let mut coefficients = vec![Scalar::new(1)];
    coefficients.extend(parts.iter().map(|(s, _)| -Scalar::new(1u64 << s)));
    Ok(affine::Statement {
        roots: rs,
        coefficients,
        constant: -range::signed(c.minimum),
    })
}
fn prove_impl(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    c: Config,
    input: Option<(&Commitment, &ProverData)>,
    x: &[i64],
    binding: &[u8],
) -> Result<(Proof, Option<SharedBitWitness>, Option<Evaluation>), &'static str> {
    let _scope = crate::metrics::Scope::new("chunk-range-gkr");
    let bind = scope(c, binding)?;
    let parts = c.parts()?;
    let (tb, ts, tv) = table(b, c)?;
    let (tr, td) = tb
        .commit_ready_named(&ts, &[tv.clone()])
        .map_err(|_| "range table")?
        .pop()
        .ok_or("range table")?;
    let public = IdentityTable {
        inner: boundary,
        root: &tr,
    };
    let mut roots = Vec::new();
    let mut data = Vec::new();
    let mut proofs = Vec::new();
    let mut top = None;
    for (i, (shift, width)) in parts.iter().copied().enumerate() {
        let v = values(c, x, shift, width)?;
        let src = source(&bind, i)?;
        let cf = fields(&v);
        if c.retain_top_bits && i + 1 == parts.len() {
            let (cr, cd) = b
                .commit_ready_named(&src, &[cf])
                .map_err(|_| "top chunk")?
                .pop()
                .ok_or("top chunk")?;
            let (p, bits) =
                range::prove_shared_bound(boundary, b, &cr, cd.clone(), &v, 0, width, &src)?;
            roots.push(cr);
            data.push(cd);
            proofs.push(PartProof::Bits(p));
            top = Some(bits);
        } else {
            let fv = flags(&v, width);
            let views = b
                .commit_ready_named(&src, &[cf.clone(), fv.clone()])
                .map_err(|_| "range chunks")?;
            let lr = lookup::Roots {
                index: views[0].0.clone(),
                value: views[0].0.clone(),
                table: tr.clone(),
            };
            let ld = lookup::Data {
                index: views[0].1.clone(),
                value: views[0].1.clone(),
                table: td.clone(),
            };
            let tag = lookup::TaggedWitness {
                statement: lookup::TaggedStatement {
                    flag: &views[1].0,
                    valid_length: 1usize << width,
                    endpoint: (1usize << width) - 1,
                },
                flag_data: &views[1].1,
                flag_values: &fv,
            };
            let p = lookup::prove_tagged_heterogeneous(
                &public,
                b,
                &tb,
                &lr,
                &ld,
                &v.iter().map(|v| *v as usize).collect::<Vec<_>>(),
                &cf,
                &tv,
                &src,
                &tag,
            )?;
            roots.push(views[0].0.clone());
            data.push(views[0].1.clone());
            proofs.push(PartProof::Lookup {
                flag: views[1].0.clone(),
                proof: p,
            });
        }
    }
    let (reconstruction, claim) = if let Some((root, input_data)) = input {
        let mut all = vec![input_data.clone()];
        all.extend(data);
        (
            Reconstruction::Committed(affine::prove(
                boundary,
                affine::Version::Variables(b.num_variables()),
                b,
                &statement(c, root, &roots)?,
                &all,
            )?),
            None,
        )
    } else {
        let (p, claim) = av::prove_virtual_column(
            boundary,
            b,
            &virtual_statement(b, c, &roots)?,
            &data,
            &bind,
            Scalar::new(1),
        )?;
        (Reconstruction::Virtual(p), Some(claim))
    };
    Ok((
        Proof {
            table: tr,
            roots,
            parts: proofs,
            reconstruction,
        },
        top,
        claim,
    ))
}
fn verify_impl(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    c: Config,
    input: Option<&Commitment>,
    p: &Proof,
    binding: &[u8],
) -> Result<Option<Evaluation>, &'static str> {
    let _scope = crate::metrics::Scope::new("chunk-range-gkr");
    let bind = scope(c, binding)?;
    let parts = c.parts()?;
    if p.parts.len() != parts.len() || p.roots.len() != parts.len() {
        return Err("chunk proof shape");
    }
    let (tb, _, _) = table(b, c)?;
    let public = IdentityTable {
        inner: boundary,
        root: &p.table,
    };
    for (i, ((_, width), proof)) in parts.iter().zip(&p.parts).enumerate() {
        let src = source(&bind, i)?;
        match proof {
            PartProof::Bits(bp) if c.retain_top_bits && i + 1 == parts.len() => {
                range::verify_bound(boundary, b, &p.roots[i], 0, *width, bp, &src)?
            }
            PartProof::Lookup { flag, proof } if !(c.retain_top_bits && i + 1 == parts.len()) => {
                let roots = lookup::Roots {
                    index: p.roots[i].clone(),
                    value: p.roots[i].clone(),
                    table: p.table.clone(),
                };
                lookup::verify_tagged_heterogeneous(
                    &public,
                    b,
                    &tb,
                    &roots,
                    proof,
                    &src,
                    &lookup::TaggedStatement {
                        flag,
                        valid_length: 1usize << width,
                        endpoint: (1usize << width) - 1,
                    },
                )?;
            }
            _ => return Err("chunk proof strategy"),
        }
    }
    match (input, &p.reconstruction) {
        (Some(root), Reconstruction::Committed(rp)) => {
            affine::verify(
                boundary,
                affine::Version::Variables(b.num_variables()),
                b,
                &statement(c, root, &p.roots)?,
                rp,
            )?;
            Ok(None)
        }
        (None, Reconstruction::Virtual(rp)) => Ok(Some(av::verify_virtual_column(
            boundary,
            b,
            &virtual_statement(b, c, &p.roots)?,
            rp,
            &bind,
            Scalar::new(1),
        )?)),
        _ => Err("chunk reconstruction mode"),
    }
}
fn virtual_statement<'a>(
    b: &'a Backend,
    c: Config,
    roots: &'a [Commitment],
) -> Result<av::Statement<'a>, &'static str> {
    let parts = c.parts()?;
    if roots.len() != parts.len() {
        return Err("chunk reconstruction shape");
    }
    let map = AxisMap::new(b.num_variables(), (0..b.num_variables()).collect())?;
    Ok(av::Statement {
        constant: -range::signed(c.minimum),
        columns: roots
            .iter()
            .zip(parts)
            .map(|(root, (shift, _))| av::Column {
                backend: b,
                root,
                coefficient: -Scalar::new(1u64 << shift),
                role: OpeningRole::Dynamic,
                map: map.clone(),
                zero_axes: vec![],
            })
            .collect(),
    })
}
pub fn prove(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    c: Config,
    input: &Commitment,
    data: &ProverData,
    x: &[i64],
    binding: &[u8],
) -> Result<(Proof, Option<SharedBitWitness>), &'static str> {
    let (p, w, _) = prove_impl(boundary, b, c, Some((input, data)), x, binding)?;
    Ok((p, w))
}
pub fn verify(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    c: Config,
    input: &Commitment,
    p: &Proof,
    binding: &[u8],
) -> Result<(), &'static str> {
    verify_impl(boundary, b, c, Some(input), p, binding)?;
    Ok(())
}
pub fn prove_virtual(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    c: Config,
    x: &[i64],
    binding: &[u8],
) -> Result<(Proof, Evaluation), &'static str> {
    let (p, _, claim) = prove_impl(boundary, b, c, None, x, binding)?;
    Ok((p, claim.ok_or("virtual chunk claim")?))
}
pub fn verify_virtual(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    c: Config,
    p: &Proof,
    binding: &[u8],
) -> Result<Evaluation, &'static str> {
    verify_impl(boundary, b, c, None, p, binding)?.ok_or("virtual chunk claim")
}

#[cfg(feature = "research-test-hooks")]
impl Proof {
    pub fn research_wrong_value(&mut self) {
        match &mut self.reconstruction {
            Reconstruction::Virtual(p) => p.research_shift_value(0, Scalar::new(1)),
            Reconstruction::Committed(p) => p.research_shift_value(0, Scalar::new(1)),
        }
    }
}
