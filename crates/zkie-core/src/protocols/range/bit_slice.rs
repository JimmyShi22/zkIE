//! Reuse an authenticated range bit plane without another decomposition.
//! The caller must verify the source range proof before trusting this slice.
use crate::pcs::whir::{Backend, Commitment, ProverData, Scalar};
use crate::protocols::{
    opening::OpeningBoundary,
    range::{self, SharedBitWitness},
    tensor::projection,
};
pub fn locate(width: u8, n: usize, bit: usize) -> Result<(usize, usize, usize), &'static str> {
    for (j, (start, size)) in range::bit_chunk_layout(width, n)?.into_iter().enumerate() {
        if bit >= start && bit < start + size {
            return Ok((j, size, bit - start));
        }
    }
    Err("bit slice index")
}
pub fn prove(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    shared: &SharedBitWitness,
    width: u8,
    bit: usize,
    root: &Commitment,
    data: &ProverData,
    binding: &[u8],
) -> Result<projection::Proof, &'static str> {
    let _scope = crate::metrics::Scope::new("reused-bit-slice");
    let (j, size, index) = locate(width, b.num_variables(), bit)?;
    let chunk = shared.chunks.get(j).ok_or("bit slice chunk")?;
    let wide = b
        .with_num_variables(b.num_variables() + size.trailing_zeros() as usize)
        .map_err(|_| "bit backend")?;
    projection::prove(
        boundary,
        b,
        &wide,
        &chunk.root,
        root,
        &chunk.data,
        data,
        index,
        binding,
    )
}
pub fn verify(
    boundary: &impl OpeningBoundary,
    b: &Backend,
    roots: &[Commitment],
    width: u8,
    bit: usize,
    root: &Commitment,
    binding: &[u8],
    p: &projection::Proof,
) -> Result<(), &'static str> {
    let _scope = crate::metrics::Scope::new("reused-bit-slice");
    let (j, size, index) = locate(width, b.num_variables(), bit)?;
    let wide = b
        .with_num_variables(b.num_variables() + size.trailing_zeros() as usize)
        .map_err(|_| "bit backend")?;
    projection::verify(
        boundary,
        b,
        &wide,
        roots.get(j).ok_or("bit root")?,
        root,
        index,
        binding,
        p,
    )
}
pub fn values(
    shared: &SharedBitWitness,
    width: u8,
    n: usize,
    bit: usize,
) -> Result<Vec<Scalar>, &'static str> {
    let (j, _, index) = locate(width, n, bit)?;
    let chunk = shared.chunks.get(j).ok_or("bit chunk")?;
    let len = 1usize << n;
    Ok(chunk
        .table
        .get(index * len..(index + 1) * len)
        .ok_or("bit plane")?
        .to_vec())
}
