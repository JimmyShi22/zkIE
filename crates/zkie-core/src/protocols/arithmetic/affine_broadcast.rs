//! Affine relation over native-dimension committed columns and full broadcasts.
//! Integer ranges and non-wrapping must be established by the caller.
use crate::pcs::whir::{
    Backend, Commitment, Context, GoldilocksSumcheckField as F, Opening, ProverData, Scalar,
};
use crate::protocols::opening::{OpeningBoundary, OpeningRole};
use crate::protocols::sumcheck::sumcheck::Field;
use crate::protocols::tensor::{axis_map::AxisMap, broadcast as tensor_broadcast};
use crate::Transcript;

pub struct Column<'a> {
    pub backend: &'a Backend,
    pub root: &'a Commitment,
    pub coefficient: Scalar,
    pub role: OpeningRole,
    pub map: AxisMap,
    /// Tensor coordinates fixed to zero in the active rectangular domain.
    pub zero_axes: Vec<usize>,
}
pub struct Statement<'a> {
    pub columns: Vec<Column<'a>>,
    pub constant: Scalar,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    values: Vec<Scalar>,
    openings: Vec<Opening>,
}
fn start(
    b: &Backend,
    s: &Statement<'_>,
    binding: &[u8],
) -> Result<(Context, Vec<Scalar>, Vec<u8>), &'static str> {
    if binding.is_empty() || s.columns.is_empty() {
        return Err("affine statement");
    }
    let mut c = b.context();
    c.append(b"zkie-affine-native-broadcast-v1", binding);
    c.append(b"columns", &(s.columns.len() as u64).to_le_bytes());
    c.append(b"constant", &F::encode(&s.constant));
    for column in &s.columns {
        if !b.compatible_except_shape(column.backend)
            || column.map.tensor_variables() != b.num_variables()
            || column.map.source_variables() != column.backend.num_variables()
        {
            return Err("affine dimensions");
        }
        let mut seen = vec![false; b.num_variables()];
        for &axis in &column.zero_axes {
            if axis >= b.num_variables() || seen[axis] || column.map.axes().contains(&axis) {
                return Err("affine zero axes");
            }
            seen[axis] = true;
            c.append(b"zero-axis", &(axis as u64).to_le_bytes());
        }
        c.append(
            b"fixed-zero-variables",
            &(column.map.fixed_zero_variables() as u64).to_le_bytes(),
        );
        c.append(b"coefficient", &F::encode(&column.coefficient));
        c.append(
            b"role",
            &[match column.role {
                OpeningRole::Static => 1,
                OpeningRole::Dynamic => 0,
            }],
        );
        for &axis in column.map.axes() {
            c.append(b"source-axis", &(axis as u64).to_le_bytes());
        }
        b.bind_commitment(column.root, &mut c)
            .map_err(|_| "affine root")?;
    }
    let point = (0..b.num_variables())
        .map(|_| c.challenge(b"affine-point"))
        .collect();
    let token = F::encode(&c.challenge(b"affine-opening-binding"));
    Ok((c, point, token))
}
pub fn prove(
    boundary: &impl OpeningBoundary,
    tensor_backend: &Backend,
    statement: &Statement<'_>,
    data: &[ProverData],
    binding: &[u8],
) -> Result<Proof, &'static str> {
    let _guard = crate::metrics::Guard::new(crate::metrics::Event::AffineProve);
    if data.len() != statement.columns.len() {
        return Err("affine data");
    }
    let (_, point, token) = start(tensor_backend, statement, binding)?;
    let mut values = Vec::new();
    let mut openings = Vec::new();
    for (i, (column, data)) in statement.columns.iter().zip(data).enumerate() {
        let mut label = token.clone();
        label.extend_from_slice(&(i as u64).to_le_bytes());
        let (value, opening) = tensor_broadcast::prove_native(
            boundary,
            column.backend,
            column.role,
            column.root,
            data,
            &column.map,
            &point,
            &label,
        )?;
        values.push(value);
        openings.push(opening);
    }
    let total = values
        .iter()
        .zip(&statement.columns)
        .fold(statement.constant, |acc, (v, col)| {
            let indicator = col
                .zero_axes
                .iter()
                .fold(Scalar::new(1), |x, &i| x * (Scalar::new(1) - point[i]));
            acc + *v * col.coefficient * indicator
        });
    if total != Scalar::new(0) {
        return Err("affine relation");
    }
    Ok(Proof { values, openings })
}
pub fn verify(
    boundary: &impl OpeningBoundary,
    tensor_backend: &Backend,
    statement: &Statement<'_>,
    proof: &Proof,
    binding: &[u8],
) -> Result<(), &'static str> {
    let _guard = crate::metrics::Guard::new(crate::metrics::Event::AffineVerify);
    if proof.values.len() != statement.columns.len()
        || proof.openings.len() != statement.columns.len()
    {
        return Err("affine proof shape");
    }
    let (_, point, token) = start(tensor_backend, statement, binding)?;
    for (i, ((column, value), opening)) in statement
        .columns
        .iter()
        .zip(&proof.values)
        .zip(&proof.openings)
        .enumerate()
    {
        let mut label = token.clone();
        label.extend_from_slice(&(i as u64).to_le_bytes());
        tensor_broadcast::verify_native(
            boundary,
            column.backend,
            column.role,
            column.root,
            &column.map,
            &point,
            *value,
            &label,
            opening,
        )?;
    }
    let total =
        proof
            .values
            .iter()
            .zip(&statement.columns)
            .fold(statement.constant, |acc, (v, col)| {
                let indicator = col
                    .zero_axes
                    .iter()
                    .fold(Scalar::new(1), |x, &i| x * (Scalar::new(1) - point[i]));
                acc + *v * col.coefficient * indicator
            });
    if total != Scalar::new(0) {
        return Err("affine relation");
    }
    Ok(())
}

/// Reduce one uncommitted full-domain affine column to authenticated columns.
/// The returned claim must be routed to that column's producer.
fn virtual_binding(binding: &[u8], coefficient: Scalar) -> Result<Vec<u8>, &'static str> {
    if binding.is_empty() || coefficient == Scalar::new(0) {
        return Err("virtual affine binding");
    }
    let mut b = binding.to_vec();
    b.extend_from_slice(b"zkie-affine-virtual-column-v1");
    b.extend_from_slice(&F::encode(&coefficient));
    Ok(b)
}
fn virtual_total(statement: &Statement<'_>, values: &[Scalar], point: &[Scalar]) -> Scalar {
    values
        .iter()
        .zip(&statement.columns)
        .fold(statement.constant, |acc, (v, col)| {
            let indicator = col
                .zero_axes
                .iter()
                .fold(Scalar::new(1), |x, &i| x * (Scalar::new(1) - point[i]));
            acc + *v * col.coefficient * indicator
        })
}
pub fn prove_virtual_column(
    boundary: &impl OpeningBoundary,
    tensor_backend: &Backend,
    statement: &Statement<'_>,
    data: &[ProverData],
    binding: &[u8],
    coefficient: Scalar,
) -> Result<(Proof, crate::protocols::multipoint::Evaluation), &'static str> {
    use p3_field::Field;
    let _metric = crate::metrics::Guard::new(crate::metrics::Event::AffineProve);
    if data.len() != statement.columns.len() {
        return Err("affine data");
    }
    let scope = virtual_binding(binding, coefficient)?;
    let (_, point, token) = start(tensor_backend, statement, &scope)?;
    let mut values = Vec::new();
    let mut openings = Vec::new();
    for (i, (column, data)) in statement.columns.iter().zip(data).enumerate() {
        let mut label = token.clone();
        label.extend_from_slice(&(i as u64).to_le_bytes());
        let (value, opening) = tensor_broadcast::prove_native(
            boundary,
            column.backend,
            column.role,
            column.root,
            data,
            &column.map,
            &point,
            &label,
        )?;
        values.push(value);
        openings.push(opening);
    }
    let value = Scalar::new(0) - virtual_total(statement, &values, &point) * coefficient.inverse();
    Ok((
        Proof { values, openings },
        crate::protocols::multipoint::Evaluation { point, value },
    ))
}
pub fn verify_virtual_column(
    boundary: &impl OpeningBoundary,
    tensor_backend: &Backend,
    statement: &Statement<'_>,
    proof: &Proof,
    binding: &[u8],
    coefficient: Scalar,
) -> Result<crate::protocols::multipoint::Evaluation, &'static str> {
    use p3_field::Field;
    let _metric = crate::metrics::Guard::new(crate::metrics::Event::AffineVerify);
    if proof.values.len() != statement.columns.len()
        || proof.openings.len() != statement.columns.len()
    {
        return Err("affine proof shape");
    }
    let scope = virtual_binding(binding, coefficient)?;
    let (_, point, token) = start(tensor_backend, statement, &scope)?;
    for (i, ((column, value), opening)) in statement
        .columns
        .iter()
        .zip(&proof.values)
        .zip(&proof.openings)
        .enumerate()
    {
        let mut label = token.clone();
        label.extend_from_slice(&(i as u64).to_le_bytes());
        tensor_broadcast::verify_native(
            boundary,
            column.backend,
            column.role,
            column.root,
            &column.map,
            &point,
            *value,
            &label,
            opening,
        )?;
    }
    let value =
        Scalar::new(0) - virtual_total(statement, &proof.values, &point) * coefficient.inverse();
    Ok(crate::protocols::multipoint::Evaluation { point, value })
}

/// Verify an affine evaluation at a downstream-selected point.
/// The point and value are transcript-bound; each native column is opened
/// using its declared axis map. No intermediate output commitment is needed.
pub fn prove_evaluation(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    s: &Statement<'_>,
    data: &[ProverData],
    binding: &[u8],
    claim: &crate::protocols::multipoint::Evaluation,
) -> Result<Proof, &'static str> {
    let _metric = crate::metrics::Guard::new(crate::metrics::Event::AffineProve);
    if data.len() != s.columns.len() || claim.point.len() != b.num_variables() {
        return Err("affine claim shape");
    }
    let mut scope = binding.to_vec();
    scope.extend_from_slice(b"affine-downstream-evaluation-v1");
    for x in &claim.point {
        scope.extend(F::encode(x));
    }
    scope.extend(F::encode(&claim.value));
    let (_, _, token) = start(b, s, &scope)?;
    let mut values = Vec::new();
    let mut openings = Vec::new();
    for (i, (col, d)) in s.columns.iter().zip(data).enumerate() {
        let mut label = token.clone();
        label.extend_from_slice(&(i as u64).to_le_bytes());
        let (v, o) = tensor_broadcast::prove_native(
            boundary,
            col.backend,
            col.role,
            col.root,
            d,
            &col.map,
            &claim.point,
            &label,
        )?;
        values.push(v);
        openings.push(o);
    }
    if virtual_total(s, &values, &claim.point) != claim.value {
        return Err("affine downstream value");
    }
    Ok(Proof { values, openings })
}
pub fn verify_evaluation(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    s: &Statement<'_>,
    binding: &[u8],
    claim: &crate::protocols::multipoint::Evaluation,
    p: &Proof,
) -> Result<(), &'static str> {
    let _metric = crate::metrics::Guard::new(crate::metrics::Event::AffineVerify);
    if p.values.len() != s.columns.len()
        || p.openings.len() != s.columns.len()
        || claim.point.len() != b.num_variables()
    {
        return Err("affine claim shape");
    }
    let mut scope = binding.to_vec();
    scope.extend_from_slice(b"affine-downstream-evaluation-v1");
    for x in &claim.point {
        scope.extend(F::encode(x));
    }
    scope.extend(F::encode(&claim.value));
    let (_, _, token) = start(b, s, &scope)?;
    for (i, ((col, v), o)) in s.columns.iter().zip(&p.values).zip(&p.openings).enumerate() {
        let mut label = token.clone();
        label.extend_from_slice(&(i as u64).to_le_bytes());
        tensor_broadcast::verify_native(
            boundary,
            col.backend,
            col.role,
            col.root,
            &col.map,
            &claim.point,
            *v,
            &label,
            o,
        )?;
    }
    if virtual_total(s, &p.values, &claim.point) != claim.value {
        return Err("affine downstream value");
    }
    Ok(())
}

#[cfg(feature = "research-test-hooks")]
impl Proof {
    pub fn research_shift_value(&mut self, index: usize, delta: Scalar) {
        if let Some(v) = self.values.get_mut(index) {
            *v += delta;
        }
    }
}
