//! Bind a row vector to its repetition across low tensor dimensions. The
//! caller must bind both roots to its model and enforce integer bounds.
use crate::pcs::whir::{Backend, Commitment, Context, Opening, ProverData, Scalar};
use crate::protocols::opening::{OpeningBoundary, OpeningRole};
use crate::Transcript;
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    value: Scalar,
    row_open: Opening,
    tensor_open: Opening,
}
fn ctx(
    b: &Backend,
    rows: &Backend,
    tensor: &Backend,
    rr: &Commitment,
    tr: &Commitment,
    binding: &[u8],
) -> Result<Context, &'static str> {
    let r = rows.num_variables();
    let t = tensor.num_variables();
    let k = t.checked_sub(r).ok_or("broadcast shape")?;
    if k > crate::protocols::shape::MAX_VARIABLES || binding.is_empty() {
        return Err("broadcast statement");
    }
    let mut c = b.context();
    c.append(b"zkie-tensor-broadcast-v1", binding);
    c.append(b"rows", &(r as u64).to_le_bytes());
    c.append(b"tensor", &(t as u64).to_le_bytes());
    b.bind_commitment(rr, &mut c).map_err(|_| "row root")?;
    b.bind_commitment(tr, &mut c).map_err(|_| "tensor root")?;
    Ok(c)
}
fn points(c: &mut Context, rows: &Backend, tensor: &Backend) -> (Vec<Scalar>, Vec<Scalar>) {
    let k = tensor.num_variables() - rows.num_variables();
    let mut tp: Vec<_> = (0..k).map(|_| c.challenge(b"broadcast-key")).collect();
    let rp: Vec<_> = (0..rows.num_variables())
        .map(|_| c.challenge(b"broadcast-row"))
        .collect();
    tp.extend_from_slice(&rp);
    (rp, tp)
}
#[allow(clippy::too_many_arguments)]
pub fn prove(
    boundary: &impl OpeningBoundary,
    rows: &Backend,
    tensor: &Backend,
    rr: &Commitment,
    tr: &Commitment,
    rd: &ProverData,
    td: &ProverData,
    binding: &[u8],
) -> Result<Proof, &'static str> {
    let mut cr = ctx(rows, rows, tensor, rr, tr, binding)?;
    let (rp, tp) = points(&mut cr, rows, tensor);
    let (row_open, value) = boundary
        .open(rows, OpeningRole::Dynamic, rr, rd.clone(), &rp, &mut cr)
        .map_err(|_| "row opening")?;
    let mut ct = ctx(tensor, rows, tensor, rr, tr, binding)?;
    let (tensor_open, other) = boundary
        .open(tensor, OpeningRole::Dynamic, tr, td.clone(), &tp, &mut ct)
        .map_err(|_| "tensor opening")?;
    if value != other {
        return Err("broadcast mismatch");
    }
    Ok(Proof {
        value,
        row_open,
        tensor_open,
    })
}
#[allow(clippy::too_many_arguments)]
pub fn verify(
    boundary: &impl OpeningBoundary,
    rows: &Backend,
    tensor: &Backend,
    rr: &Commitment,
    tr: &Commitment,
    binding: &[u8],
    p: &Proof,
) -> Result<(), &'static str> {
    let mut cr = ctx(rows, rows, tensor, rr, tr, binding)?;
    let (rp, tp) = points(&mut cr, rows, tensor);
    boundary
        .verify(
            rows,
            OpeningRole::Dynamic,
            rr,
            &rp,
            &p.value,
            &p.row_open,
            &mut cr,
        )
        .map_err(|_| "row opening")?;
    let mut ct = ctx(tensor, rows, tensor, rr, tr, binding)?;
    boundary
        .verify(
            tensor,
            OpeningRole::Dynamic,
            tr,
            &tp,
            &p.value,
            &p.tensor_open,
            &mut ct,
        )
        .map_err(|_| "tensor opening")
}

/// Maps source MLE coordinates into tensor coordinates for a complete,
/// unmasked broadcast. Masked or padded valid regions must be constrained by
/// the enclosing relation; dropping coordinates alone does not prove a mask.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AxisMap {
    tensor_variables: usize,
    source_to_tensor: Vec<usize>,
    fixed_zero_variables: usize,
}
impl AxisMap {
    pub fn new(
        tensor_variables: usize,
        source_to_tensor: Vec<usize>,
    ) -> Result<Self, &'static str> {
        if tensor_variables > crate::protocols::shape::MAX_VARIABLES
            || source_to_tensor.len() > tensor_variables
        {
            return Err("broadcast dimensions");
        }
        let mut seen = vec![false; tensor_variables];
        for &axis in &source_to_tensor {
            if axis >= tensor_variables || seen[axis] {
                return Err("broadcast axis mapping");
            }
            seen[axis] = true;
        }
        Ok(Self {
            tensor_variables,
            source_to_tensor,
            fixed_zero_variables: 0,
        })
    }
    /// Additional backend-only padding coordinates are fixed at zero.
    pub fn with_fixed_zeros(mut self, count: usize) -> Result<Self, &'static str> {
        if self
            .source_to_tensor
            .len()
            .checked_add(count)
            .ok_or("broadcast dimensions")?
            > crate::protocols::shape::MAX_VARIABLES
        {
            return Err("broadcast dimensions");
        }
        self.fixed_zero_variables = count;
        Ok(self)
    }
    pub fn fixed_zero_variables(&self) -> usize {
        self.fixed_zero_variables
    }
    pub fn source_variables(&self) -> usize {
        self.source_to_tensor.len() + self.fixed_zero_variables
    }
    pub fn tensor_variables(&self) -> usize {
        self.tensor_variables
    }
    pub fn axes(&self) -> &[usize] {
        &self.source_to_tensor
    }
    pub fn source_point(&self, tensor_point: &[Scalar]) -> Result<Vec<Scalar>, &'static str> {
        if tensor_point.len() != self.tensor_variables {
            return Err("broadcast point shape");
        }
        let mut point: Vec<_> = self
            .source_to_tensor
            .iter()
            .map(|&axis| tensor_point[axis])
            .collect();
        point.resize(self.source_variables(), Scalar::new(0));
        Ok(point)
    }
}

#[cfg(test)]
mod axis_map_tests {
    use super::*;
    #[test]
    fn maps_rows_columns_and_permuted_bits() {
        let p: Vec<_> = (1..=5).map(Scalar::new).collect();
        assert_eq!(
            AxisMap::new(5, vec![3, 4])
                .unwrap()
                .source_point(&p)
                .unwrap(),
            vec![p[3], p[4]]
        );
        assert_eq!(
            AxisMap::new(5, vec![0, 1, 2])
                .unwrap()
                .source_point(&p)
                .unwrap(),
            vec![p[0], p[1], p[2]]
        );
        assert_eq!(
            AxisMap::new(5, vec![4, 0, 2])
                .unwrap()
                .source_point(&p)
                .unwrap(),
            vec![p[4], p[0], p[2]]
        );
        assert!(AxisMap::new(5, vec![1, 1]).is_err());
        assert!(AxisMap::new(5, vec![5]).is_err());
        assert!(AxisMap::new(5, vec![0])
            .unwrap()
            .source_point(&p[..4])
            .is_err());
    }
}

/// Opening of a native-dimension source at the point obtained by mapping a
/// complete broadcast claim. The enclosing relation authenticates the tensor
/// claim and separately proves any masking or partial valid-region relation.
fn native_context(
    backend: &Backend,
    root: &Commitment,
    map: &AxisMap,
    tensor_point: &[Scalar],
    binding: &[u8],
) -> Result<Context, &'static str> {
    use p3_field::PrimeField64;
    if binding.is_empty() || backend.num_variables() != map.source_variables() {
        return Err("native broadcast statement");
    }
    map.source_point(tensor_point)?;
    let mut c = backend.context();
    c.append(b"zkie-native-broadcast-v1", binding);
    c.append(
        b"tensor-variables",
        &(map.tensor_variables as u64).to_le_bytes(),
    );
    for &axis in &map.source_to_tensor {
        c.append(b"source-axis", &(axis as u64).to_le_bytes());
    }
    c.append(
        b"fixed-zero-variables",
        &(map.fixed_zero_variables as u64).to_le_bytes(),
    );
    for x in tensor_point {
        c.append(b"tensor-point", &x.as_canonical_u64().to_le_bytes());
    }
    backend
        .bind_commitment(root, &mut c)
        .map_err(|_| "native root")?;
    Ok(c)
}
pub fn prove_native(
    boundary: &impl OpeningBoundary,
    backend: &Backend,
    role: OpeningRole,
    root: &Commitment,
    data: &ProverData,
    map: &AxisMap,
    tensor_point: &[Scalar],
    binding: &[u8],
) -> Result<(Scalar, Opening), &'static str> {
    let mut c = native_context(backend, root, map, tensor_point, binding)?;
    let point = map.source_point(tensor_point)?;
    let (opening, value) = boundary
        .open(backend, role, root, data.clone(), &point, &mut c)
        .map_err(|_| "native broadcast opening")?;
    Ok((value, opening))
}
pub fn verify_native(
    boundary: &impl OpeningBoundary,
    backend: &Backend,
    role: OpeningRole,
    root: &Commitment,
    map: &AxisMap,
    tensor_point: &[Scalar],
    value: Scalar,
    binding: &[u8],
    proof: &Opening,
) -> Result<(), &'static str> {
    let mut c = native_context(backend, root, map, tensor_point, binding)?;
    let point = map.source_point(tensor_point)?;
    boundary
        .verify(backend, role, root, &point, &value, proof, &mut c)
        .map_err(|_| "native broadcast opening")
}
