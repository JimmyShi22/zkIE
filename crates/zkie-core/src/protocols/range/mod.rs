//! Offset range argument using bit tensors and per-chunk claim aggregation.
//! Returned data claims must still be authenticated by the caller.
const CENTERED_MAX: i128 = ((1u128 << 64) - (1u128 << 32)) as i128 / 2;

pub fn checked_bounds(min: i64, width: u8) -> Result<(), &'static str> {
    if width == 0 || width > 62 {
        return Err("width");
    }
    let lo = i128::from(min);
    let hi = lo + ((1i128 << width) - 1);
    if lo < -CENTERED_MAX || hi > CENTERED_MAX {
        return Err("centered range");
    }
    Ok(())
}
pub fn signed(x: i64) -> Scalar {
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}

pub fn decompose(values: &[i64], min: i64, width: u8) -> Result<Vec<Vec<Scalar>>, &'static str> {
    checked_bounds(min, width)?;
    let offsets: Vec<u64> = values
        .iter()
        .map(|&x| i128::from(x) - i128::from(min))
        .map(|x| {
            if x >= 0 && x < (1i128 << width) {
                Ok(x as u64)
            } else {
                Err("out of range")
            }
        })
        .collect::<Result<_, _>>()?;
    let planes: Vec<Vec<Scalar>> = (0..width)
        .map(|i| offsets.iter().map(|x| Scalar::new((x >> i) & 1)).collect())
        .collect();
    Ok(planes)
}

use super::{
    multipoint,
    opening::{OpeningBoundary, OpeningRole},
    shape::Shape,
    sumcheck::{mul_reduction, product_sumcheck, sumcheck::Field},
};
use crate::{
    pcs::whir::{
        Backend, Commitment, Context, GoldilocksSumcheckField as F, Opening, ProverData, Scalar,
    },
    Transcript,
};
#[derive(serde::Serialize, serde::Deserialize)]
struct Chunk {
    sum: Scalar,
    reconstruction: product_sumcheck::Proof<Scalar>,
    reconstruction_value: Scalar,
    boolean: mul_reduction::Proof<Scalar>,
    boolean_value: Scalar,
    merge: multipoint::Proof,
    opening: Opening,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    roots: Vec<Commitment>,
    value: Scalar,
    value_opening: Opening,
    chunks: Vec<Chunk>,
}
impl Proof {
    #[doc(hidden)]
    pub fn research_shift_bit(&mut self, index: usize, delta: Scalar) {
        if let Some(c) = self.chunks.get_mut(index) {
            c.reconstruction_value += delta;
        }
    }
    #[doc(hidden)]
    pub fn research_shift_boolean(&mut self, index: usize, delta: Scalar) {
        if let Some(c) = self.chunks.get_mut(index) {
            c.boolean_value += delta;
        }
    }
}
fn chunks(width: u8, n: usize) -> Result<Vec<(usize, usize)>, &'static str> {
    checked_bounds(0, width)?;
    Shape::new(n)?;
    let max = 1usize
        .checked_shl((20 - n) as u32)
        .ok_or("chunk capacity")?;
    let mut out = Vec::new();
    let mut start = 0usize;
    while start < width as usize {
        let rem = width as usize - start;
        let mut size = max;
        while size > rem {
            size /= 2;
        }
        if size == 0 {
            return Err("chunk shape");
        }
        out.push((start, size));
        start += size;
    }
    Ok(out)
}
fn bind(
    b: &Backend,
    root: &Commitment,
    bits: &[Commitment],
    min: i64,
    width: u8,
    external: Option<&[u8]>,
) -> Result<Context, &'static str> {
    checked_bounds(min, width)?;
    let n = b.num_variables();
    let layout = chunks(width, n)?;
    if bits.len() != layout.len() {
        return Err("chunk count");
    }
    let mut c = b.context();
    c.append(b"zkie-range-tensor-v1", &(n as u64).to_le_bytes());
    c.append(b"minimum", &min.to_le_bytes());
    c.append(b"width", &[width]);
    if let Some(x) = external {
        if x.is_empty() {
            return Err("empty range binding");
        }
        c.append(b"range-external-binding-v1", x);
    }
    b.bind_commitment(root, &mut c).map_err(|_| "range root")?;
    for (root, (start, size)) in bits.iter().zip(layout) {
        c.append(b"chunk-start", &(start as u64).to_le_bytes());
        c.append(b"chunk-width", &(size as u64).to_le_bytes());
        b.bind_commitment(root, &mut c).map_err(|_| "bit root")?;
    }
    Ok(c)
}
fn point(c: &mut Context, label: &'static [u8], n: usize) -> Vec<Scalar> {
    (0..n).map(|_| c.challenge(label)).collect()
}
fn basis(p: &[Scalar]) -> Vec<Scalar> {
    let mut v = vec![Scalar::new(1)];
    for &r in p {
        let n = v.len();
        v.resize(2 * n, Scalar::new(0));
        for i in 0..n {
            let x = v[i];
            v[i] = x * (Scalar::new(1) - r);
            v[i + n] = x * r;
        }
    }
    v
}
fn weight(
    point: &[Scalar],
    r: &[Scalar],
    start: usize,
    size: usize,
) -> Result<Scalar, &'static str> {
    if point.len() != r.len() + size.trailing_zeros() as usize {
        return Err("weight point");
    }
    let eq = mul_reduction::equality::<F>(&point[..r.len()], r).map_err(|_| "weight eq")?;
    let b = basis(&point[r.len()..]);
    let weights = b.iter().enumerate().fold(Scalar::new(0), |a, (j, x)| {
        a + *x * Scalar::new(1u64 << (start + j))
    });
    Ok(eq * weights)
}
fn child(
    b: &Backend,
    root: &Commitment,
    seed: Scalar,
    start: usize,
    size: usize,
) -> Result<Context, &'static str> {
    let mut c = b.context();
    c.append(b"zkie-range-tensor-chunk-v1", &F::encode(&seed));
    c.append(b"start", &(start as u64).to_le_bytes());
    c.append(b"width", &(size as u64).to_le_bytes());
    b.bind_commitment(root, &mut c).map_err(|_| "chunk root")?;
    Ok(c)
}
fn tensor(values: &[i64], min: i64, start: usize, size: usize) -> Vec<Scalar> {
    let mut out = Vec::with_capacity(values.len() * size);
    for j in start..start + size {
        out.extend(
            values
                .iter()
                .map(|&x| Scalar::new((((i128::from(x) - i128::from(min)) as u64) >> j) & 1)),
        );
    }
    out
}
fn weighted_table(r: &[Scalar], start: usize, size: usize) -> Vec<Scalar> {
    let b = basis(r);
    let mut result = Vec::with_capacity(b.len() * size);
    for j in start..start + size {
        let p = Scalar::new(1u64 << j);
        result.extend(b.iter().map(|x| *x * p));
    }
    result
}
pub fn prove(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    expected: &Commitment,
    data: ProverData,
    values: &[i64],
    min: i64,
    width: u8,
) -> Result<Proof, &'static str> {
    prove_impl(boundary, b, expected, data, values, min, width, None)
}
pub fn prove_bound(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    expected: &Commitment,
    data: ProverData,
    values: &[i64],
    min: i64,
    width: u8,
    binding: &[u8],
) -> Result<Proof, &'static str> {
    prove_impl(
        boundary,
        b,
        expected,
        data,
        values,
        min,
        width,
        Some(binding),
    )
}
fn prove_impl(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    expected: &Commitment,
    data: ProverData,
    values: &[i64],
    min: i64,
    width: u8,
    external: Option<&[u8]>,
) -> Result<Proof, &'static str> {
    prove_with_tensors(
        boundary, b, expected, data, values, min, width, external, None,
    )
}
fn prove_with_tensors(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    expected: &Commitment,
    data: ProverData,
    values: &[i64],
    min: i64,
    width: u8,
    external: Option<&[u8]>,
    override_bits: Option<Vec<Vec<Scalar>>>,
) -> Result<Proof, &'static str> {
    let _metric = crate::metrics::Guard::new(crate::metrics::Event::RangeProve);
    let trace_start = std::env::var_os("ZKIE_RANGE_TRACE").map(|_| std::time::Instant::now());
    checked_bounds(min, width)?;
    let n = b.num_variables();
    let shape = Shape::new(n)?;
    if values.len() != shape.lanes() {
        return Err("shape");
    }
    for &x in values {
        let d = i128::from(x) - i128::from(min);
        if d < 0 || d >= (1i128 << width) {
            return Err("out of range");
        }
    }
    let layout = chunks(width, n)?;
    if std::env::var_os("ZKIE_RANGE_TRACE").is_some() {
        eprintln!(
            "tensor_range variables={n} width={width} bit_elements={} chunks={layout:?}",
            shape.lanes() * width as usize
        );
    }
    let mut tables = Vec::new();
    let mut roots = Vec::new();
    let mut datas = Vec::new();
    for (index, &(start, size)) in layout.iter().enumerate() {
        let bit = match &override_bits {
            Some(v) => v.get(index).cloned().ok_or("override shape")?,
            None => tensor(values, min, start, size),
        };
        if bit.len() != values.len() * size {
            return Err("override shape");
        }
        let cb = b
            .with_num_variables(n + size.trailing_zeros() as usize)
            .map_err(|_| "tensor backend")?;
        let (root, d) = cb
            .commit(&bit, &mut cb.context())
            .map_err(|_| "bit tensor commit")?;
        tables.push(bit);
        roots.push(root);
        datas.push(d);
    }
    let mut parent = bind(b, expected, &roots, min, width, external)?;
    let r = point(&mut parent, b"recomposition-point", n);
    let (value_opening, value) = boundary
        .open(b, OpeningRole::Dynamic, expected, data, &r, &mut parent)
        .map_err(|_| "open value")?;
    let mut sums = Vec::new();
    for (table, &(start, size)) in tables.iter().zip(&layout) {
        let weights = weighted_table(&r, start, size);
        sums.push(
            table
                .iter()
                .zip(weights)
                .fold(Scalar::new(0), |a, (x, w)| a + *x * w),
        );
    }
    if sums.iter().fold(signed(min), |a, x| a + *x) != value {
        return Err("recomposition");
    }
    for sum in &sums {
        parent.append(b"chunk-sum", &F::encode(sum));
    }
    let mut proofs = Vec::new();
    for (i, &(start, size)) in layout.iter().enumerate() {
        let cb = b
            .with_num_variables(n + size.trailing_zeros() as usize)
            .map_err(|_| "tensor backend")?;
        let seed = parent.challenge(b"chunk-seed");
        let mut ctx = child(&cb, &roots[i], seed, start, size)?;
        let table = &tables[i];
        let weights = weighted_table(&r, start, size);
        let (sum, reconstruction, end) = product_sumcheck::prove::<F, _>(table, &weights, &mut ctx)
            .map_err(|_| "reconstruction sumcheck")?;
        if sum != sums[i] || end.right != weight(&end.claim.point, &r, start, size)? {
            return Err("reconstruction terminal");
        }
        ctx.append(b"reconstruction-value", &F::encode(&end.left));
        let br = point(&mut ctx, b"boolean-point", cb.num_variables());
        let minus: Vec<_> = table.iter().map(|x| *x - Scalar::new(1)).collect();
        let (zero, boolean, bend) = mul_reduction::prove::<F, _>(table, &minus, &br, &mut ctx)
            .map_err(|_| "boolean sumcheck")?;
        if zero != Scalar::new(0) || bend.right != bend.left - Scalar::new(1) {
            return Err("not boolean");
        }
        let claims = [
            multipoint::Evaluation {
                point: end.claim.point,
                value: end.left,
            },
            multipoint::Evaluation {
                point: bend.claim.point,
                value: bend.left,
            },
        ];
        let (merged, merge) = {
            let _metric = crate::metrics::Guard::new(crate::metrics::Event::RangeBitMergeProve);
            multipoint::prove(&mut ctx, 0, &claims, table)?
        };
        let (opening, opened) = boundary
            .open(
                &cb,
                OpeningRole::Dynamic,
                &roots[i],
                datas[i].clone(),
                &merged.point,
                &mut ctx,
            )
            .map_err(|_| "tensor opening")?;
        if opened != merged.value {
            return Err("tensor opening value");
        }
        proofs.push(Chunk {
            sum,
            reconstruction,
            reconstruction_value: end.left,
            boolean,
            boolean_value: bend.left,
            merge,
            opening,
        });
    }
    if let Some(started) = trace_start {
        eprintln!(
            "tensor_range_done variables={n} width={width} elapsed_ns={}",
            started.elapsed().as_nanos()
        );
    }
    Ok(Proof {
        roots,
        value,
        value_opening,
        chunks: proofs,
    })
}
pub fn verify(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    expected: &Commitment,
    min: i64,
    width: u8,
    p: &Proof,
) -> Result<(), &'static str> {
    verify_impl(boundary, b, expected, min, width, p, None)
}
pub fn verify_bound(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    expected: &Commitment,
    min: i64,
    width: u8,
    p: &Proof,
    binding: &[u8],
) -> Result<(), &'static str> {
    verify_impl(boundary, b, expected, min, width, p, Some(binding))
}
pub fn bound_claim(
    b: &Backend,
    expected: &Commitment,
    min: i64,
    width: u8,
    p: &Proof,
    binding: &[u8],
) -> Result<(Vec<Scalar>, Scalar), &'static str> {
    let mut ctx = bind(b, expected, &p.roots, min, width, Some(binding))?;
    Ok((
        point(&mut ctx, b"recomposition-point", b.num_variables()),
        p.value,
    ))
}
fn verify_impl(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    expected: &Commitment,
    min: i64,
    width: u8,
    p: &Proof,
    external: Option<&[u8]>,
) -> Result<(), &'static str> {
    let _metric = crate::metrics::Guard::new(crate::metrics::Event::RangeVerify);
    let n = b.num_variables();
    let layout = chunks(width, n)?;
    if p.chunks.len() != layout.len() {
        return Err("chunk count");
    }
    let mut parent = bind(b, expected, &p.roots, min, width, external)?;
    let r = point(&mut parent, b"recomposition-point", n);
    boundary
        .verify(
            b,
            OpeningRole::Dynamic,
            expected,
            &r,
            &p.value,
            &p.value_opening,
            &mut parent,
        )
        .map_err(|_| "value opening")?;
    if p.chunks.iter().fold(signed(min), |a, c| a + c.sum) != p.value {
        return Err("recomposition");
    }
    for c in &p.chunks {
        parent.append(b"chunk-sum", &F::encode(&c.sum));
    }
    for (i, &(start, size)) in layout.iter().enumerate() {
        let cb = b
            .with_num_variables(n + size.trailing_zeros() as usize)
            .map_err(|_| "tensor backend")?;
        let seed = parent.challenge(b"chunk-seed");
        let mut ctx = child(&cb, &p.roots[i], seed, start, size)?;
        let c = &p.chunks[i];
        let end = product_sumcheck::verify::<F, _>(
            cb.num_variables(),
            &c.sum,
            &c.reconstruction,
            &mut ctx,
        )
        .map_err(|_| "reconstruction sumcheck")?;
        if end.product != c.reconstruction_value * weight(&end.point, &r, start, size)? {
            return Err("reconstruction terminal");
        }
        ctx.append(b"reconstruction-value", &F::encode(&c.reconstruction_value));
        let br = point(&mut ctx, b"boolean-point", cb.num_variables());
        let bend = mul_reduction::verify::<F, _>(&br, &Scalar::new(0), &c.boolean, &mut ctx)
            .map_err(|_| "boolean sumcheck")?;
        if bend.claim != bend.weight * c.boolean_value * (c.boolean_value - Scalar::new(1)) {
            return Err("boolean terminal");
        }
        let claims = [
            multipoint::Evaluation {
                point: end.point,
                value: c.reconstruction_value,
            },
            multipoint::Evaluation {
                point: bend.point,
                value: c.boolean_value,
            },
        ];
        let merged = {
            let _metric = crate::metrics::Guard::new(crate::metrics::Event::RangeBitMergeVerify);
            multipoint::verify(&mut ctx, 0, &claims, &c.merge)?
        };
        boundary
            .verify(
                &cb,
                OpeningRole::Dynamic,
                &p.roots[i],
                &merged.point,
                &merged.value,
                &c.opening,
                &mut ctx,
            )
            .map_err(|_| "tensor opening")?;
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::pcs::whir::Parameters;
    use crate::OpeningVerifier;
    struct Direct;
    impl OpeningBoundary for Direct {
        fn open(
            &self,
            b: &Backend,
            _: OpeningRole,
            _: &Commitment,
            d: ProverData,
            p: &Vec<Scalar>,
            c: &mut Context,
        ) -> Result<(Opening, Scalar), &'static str> {
            b.open(d, p, c).map_err(|_| "open")
        }
        fn verify(
            &self,
            b: &Backend,
            _: OpeningRole,
            r: &Commitment,
            p: &Vec<Scalar>,
            v: &Scalar,
            o: &Opening,
            c: &mut Context,
        ) -> Result<(), &'static str> {
            b.verify_opening(r, p, v, o, c).map_err(|_| "verify")
        }
    }
    #[test]
    fn tensor_ranges_and_negatives() {
        let b = Backend::new(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let values: Vec<i64> = (0..256).map(|i| i % 128 - 49).collect();
        let table: Vec<_> = values.iter().map(|&x| signed(x)).collect();
        let (root, data) = b.commit(&table, &mut b.context()).unwrap();
        let mut p = prove(&Direct, &b, &root, data.clone(), &values, -49, 7).unwrap();
        assert!(verify(&Direct, &b, &root, -49, 7, &p).is_ok());
        assert_eq!(chunks(7, 8).unwrap(), vec![(0, 4), (4, 2), (6, 1)]);
        assert_eq!(chunks(28, 16).unwrap(), vec![(0, 16), (16, 8), (24, 4)]);
        assert!(verify(&Direct, &b, &root, -48, 7, &p).is_err());
        assert!(verify(&Direct, &b, &root, -49, 6, &p).is_err());
        p.chunks[0].sum += Scalar::new(1);
        assert!(verify(&Direct, &b, &root, -49, 7, &p).is_err());
        p.chunks[0].sum -= Scalar::new(1);
        p.chunks[0].boolean_value += Scalar::new(1);
        assert!(verify(&Direct, &b, &root, -49, 7, &p).is_err());
        p.chunks[0].boolean_value -= Scalar::new(1);
        p.chunks[0].reconstruction_value += Scalar::new(1);
        assert!(verify(&Direct, &b, &root, -49, 7, &p).is_err());
        p.chunks[0].reconstruction_value -= Scalar::new(1);
        p.roots.push(p.roots[0].clone());
        assert!(verify(&Direct, &b, &root, -49, 7, &p).is_err());
        p.roots.pop();
        p.chunks.pop();
        assert!(verify(&Direct, &b, &root, -49, 7, &p).is_err());
        let mut outside = values.clone();
        outside[0] = 79;
        assert!(prove(&Direct, &b, &root, data.clone(), &outside, -49, 7).is_err());
        let layout = chunks(7, 8).unwrap();
        let mut bad: Vec<_> = layout
            .iter()
            .map(|&(j, n)| tensor(&values, -49, j, n))
            .collect();
        bad[0][0] += Scalar::new(2);
        bad[0][values.len()] -= Scalar::new(1);
        assert!(
            prove_with_tensors(&Direct, &b, &root, data, &values, -49, 7, None, Some(bad)).is_err()
        );
    }
    #[test]
    fn supported_widths_and_endpoints() {
        let b = Backend::new(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        for (min, width) in [(0, 1), (-128, 8), (-(1 << 27), 28), (-100, 62)] {
            let high = (i128::from(min) + (1i128 << width) - 1) as i64;
            let values: Vec<_> = (0..256)
                .map(|i| if i % 2 == 0 { min } else { high })
                .collect();
            let table: Vec<_> = values.iter().copied().map(signed).collect();
            let (root, data) = b.commit(&table, &mut b.context()).unwrap();
            let proof = prove(&Direct, &b, &root, data, &values, min, width).unwrap();
            verify(&Direct, &b, &root, min, width, &proof).unwrap();
        }
    }
}
