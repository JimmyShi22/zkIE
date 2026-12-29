//! Virtual fraction-sum tree. Terminal numerator/denominator claims are obligations
//! of the caller; no intermediate polynomial is committed by this module.
use crate::{
    protocols::sumcheck::{
        equality,
        mul_reduction::{self, CubicField, Round},
    },
    Transcript,
};

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Layer<E> {
    pub rounds: Vec<Round<E>>,
    pub children: [E; 4],
}
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename = "zkie_gkr")]
pub struct Proof<E> {
    pub numerator: E,
    pub denominator: E,
    pub layers: Vec<Layer<E>>,
}
pub struct Terminal<E> {
    pub point: Vec<E>,
    pub numerator: E,
    pub denominator: E,
}
fn one<F: CubicField>() -> F::Element {
    F::add(&F::inverse_two(), &F::inverse_two())
}
fn combine<F: CubicField>(x: &[F::Element; 4], alpha: &F::Element) -> F::Element {
    F::add(
        &F::add(&F::mul(&x[0], &x[3]), &F::mul(&x[1], &x[2])),
        &F::mul(alpha, &F::mul(&x[2], &x[3])),
    )
}
fn absorb<F: CubicField, T: Transcript<Challenge = F::Element>>(
    label: &'static [u8],
    xs: &[F::Element],
    t: &mut T,
) {
    for x in xs {
        t.append(label, &F::encode(x));
    }
}
fn start<F: CubicField, T: Transcript<Challenge = F::Element>>(
    n: usize,
    p: &Proof<F::Element>,
    t: &mut T,
) -> Result<(), &'static str> {
    if n == 0 || n >= usize::BITS as usize || p.layers.len() != n || p.denominator == F::zero() {
        return Err("fraction tree shape or zero denominator");
    }
    t.append(b"zkie-fraction-sum-tree-v1", &(n as u64).to_le_bytes());
    absorb::<F, T>(
        b"fraction-root",
        &[p.numerator.clone(), p.denominator.clone()],
        t,
    );
    Ok(())
}
fn interpolate<F: CubicField>(x: &F::Element, y: &F::Element, r: &F::Element) -> F::Element {
    F::add(x, &F::mul(r, &F::sub(y, x)))
}

/// The caller has already bound source polynomials and compression challenges.
pub fn prove<F: CubicField, T: Transcript<Challenge = F::Element>>(
    num: &[F::Element],
    den: &[F::Element],
    t: &mut T,
) -> Result<(Proof<F::Element>, Terminal<F::Element>), &'static str> {
    let _metric = crate::metrics::Guard::new(crate::metrics::Event::FractionTreeProve);
    if num.len() != den.len() || num.len() < 2 || !num.len().is_power_of_two() {
        return Err("fraction tree shape");
    }
    let n = num.len().trailing_zeros() as usize;
    let mut levels = vec![(num.to_vec(), den.to_vec())];
    while levels.last().unwrap().0.len() > 1 {
        let (a, b) = levels.last().unwrap();
        let mut aa = Vec::with_capacity(a.len() / 2);
        let mut bb = Vec::with_capacity(a.len() / 2);
        for i in 0..a.len() / 2 {
            aa.push(F::add(
                &F::mul(&a[2 * i], &b[2 * i + 1]),
                &F::mul(&a[2 * i + 1], &b[2 * i]),
            ));
            bb.push(F::mul(&b[2 * i], &b[2 * i + 1]));
        }
        levels.push((aa, bb));
    }
    let (a, b) = levels.pop().unwrap();
    let mut p = Proof {
        numerator: a[0].clone(),
        denominator: b[0].clone(),
        layers: Vec::with_capacity(n),
    };
    // Validate shape before any challenge, with the expected layer count.
    if p.denominator == F::zero() {
        return Err("fraction tree zero denominator");
    }
    t.append(b"zkie-fraction-sum-tree-v1", &(n as u64).to_le_bytes());
    absorb::<F, T>(
        b"fraction-root",
        &[p.numerator.clone(), p.denominator.clone()],
        t,
    );
    let mut point = Vec::new();
    let mut nv = p.numerator.clone();
    let mut dv = p.denominator.clone();
    for (a, b) in levels.into_iter().rev() {
        let _metric = crate::metrics::Guard::new(crate::metrics::Event::FractionLayerProve);
        let alpha = t.challenge(b"fraction-numerator-denominator-mix");
        let mut claim = F::add(&nv, &F::mul(&alpha, &dv));
        let mut cols: [Vec<F::Element>; 4] =
            std::array::from_fn(|_| Vec::with_capacity(a.len() / 2));
        for i in 0..a.len() / 2 {
            cols[0].push(a[2 * i].clone());
            cols[1].push(a[2 * i + 1].clone());
            cols[2].push(b[2 * i].clone());
            cols[3].push(b[2 * i + 1].clone());
        }
        let mut w = equality::basis::<F>(&point, one::<F>());
        let mut rounds = Vec::with_capacity(point.len());
        let mut next = Vec::with_capacity(point.len() + 1);
        while w.len() > 1 {
            let mut vals = std::array::from_fn(|_| F::zero());
            for i in 0..w.len() / 2 {
                let mut x = std::array::from_fn(|j| cols[j][2 * i].clone());
                let dx: [F::Element; 4] =
                    std::array::from_fn(|j| F::sub(&cols[j][2 * i + 1], &cols[j][2 * i]));
                let mut ww = w[2 * i].clone();
                let dw = F::sub(&w[2 * i + 1], &w[2 * i]);
                for v in &mut vals {
                    *v = F::add(v, &F::mul(&ww, &combine::<F>(&x, &alpha)));
                    for j in 0..4 {
                        x[j] = F::add(&x[j], &dx[j]);
                    }
                    ww = F::add(&ww, &dw);
                }
            }
            let m = Round { values: vals };
            if F::add(&m.values[0], &m.values[1]) != claim {
                return Err("fraction tree round");
            }
            absorb::<F, T>(b"fraction-cubic-round", &m.values, t);
            let r = t.challenge(b"fraction-sumcheck");
            claim = mul_reduction::evaluate::<F>(&m, &r);
            for c in &mut cols {
                for i in 0..c.len() / 2 {
                    c[i] = interpolate::<F>(&c[2 * i], &c[2 * i + 1], &r);
                }
                c.truncate(c.len() / 2);
            }
            for i in 0..w.len() / 2 {
                w[i] = interpolate::<F>(&w[2 * i], &w[2 * i + 1], &r);
            }
            w.truncate(w.len() / 2);
            next.push(r);
            rounds.push(m);
        }
        let children = std::array::from_fn(|j| cols[j][0].clone());
        if claim != F::mul(&w[0], &combine::<F>(&children, &alpha)) {
            return Err("fraction tree terminal");
        }
        absorb::<F, T>(b"fraction-children", &children, t);
        let r = t.challenge(b"fraction-child-mix");
        nv = interpolate::<F>(&children[0], &children[1], &r);
        dv = interpolate::<F>(&children[2], &children[3], &r);
        next.insert(0, r);
        point = next;
        p.layers.push(Layer { rounds, children });
    }
    Ok((
        p,
        Terminal {
            point,
            numerator: nv,
            denominator: dv,
        },
    ))
}
pub fn verify<F: CubicField, T: Transcript<Challenge = F::Element>>(
    n: usize,
    p: &Proof<F::Element>,
    t: &mut T,
) -> Result<Terminal<F::Element>, &'static str> {
    let _metric = crate::metrics::Guard::new(crate::metrics::Event::FractionTreeVerify);
    start::<F, T>(n, p, t)?;
    let mut point = Vec::new();
    let mut nv = p.numerator.clone();
    let mut dv = p.denominator.clone();
    for (depth, layer) in p.layers.iter().enumerate() {
        let _metric = crate::metrics::Guard::new(crate::metrics::Event::FractionLayerVerify);
        if layer.rounds.len() != depth {
            return Err("fraction tree layer count");
        }
        let alpha = t.challenge(b"fraction-numerator-denominator-mix");
        let mut claim = F::add(&nv, &F::mul(&alpha, &dv));
        let mut next = Vec::new();
        for m in &layer.rounds {
            if F::add(&m.values[0], &m.values[1]) != claim {
                return Err("fraction tree round");
            }
            absorb::<F, T>(b"fraction-cubic-round", &m.values, t);
            let r = t.challenge(b"fraction-sumcheck");
            claim = mul_reduction::evaluate::<F>(m, &r);
            next.push(r);
        }
        let weight =
            mul_reduction::equality::<F>(&point, &next).map_err(|_| "fraction equality")?;
        if claim != F::mul(&weight, &combine::<F>(&layer.children, &alpha)) {
            return Err("fraction tree terminal");
        }
        absorb::<F, T>(b"fraction-children", &layer.children, t);
        let r = t.challenge(b"fraction-child-mix");
        nv = interpolate::<F>(&layer.children[0], &layer.children[1], &r);
        dv = interpolate::<F>(&layer.children[2], &layer.children[3], &r);
        next.insert(0, r);
        point = next;
    }
    Ok(Terminal {
        point,
        numerator: nv,
        denominator: dv,
    })
}
