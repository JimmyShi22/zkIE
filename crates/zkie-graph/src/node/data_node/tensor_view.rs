//! Direct claims for a batch/feature view of row-major producer chunks.
//! Returned claims must be independently routed to the exact source chunks.
use crate::Claim;
use zkie_core::pcs::whir::Scalar;
type C = Claim<Vec<Scalar>, Scalar>;
#[derive(Clone, Copy)]
pub struct Layout {
    pub batches: usize,
    pub tokens: usize,
    pub features: usize,
    pub source_chunk: usize,
    pub offset: usize,
    pub source_chunks: usize,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Proof {
    values: Vec<Scalar>,
}
/// Map an evaluation claim through a transpose of the two least-significant
/// tensor axes. All higher axes retain their order and the value is unchanged.
/// The dimensions are powers of two, as required by the MLE layout.
pub fn swap_minor_axes(claim: &C, minor_len: usize, next_len: usize) -> Result<C, &'static str> {
    if !minor_len.is_power_of_two() || !next_len.is_power_of_two() {
        return Err("transpose axis shape");
    }
    let minor_bits = minor_len.trailing_zeros() as usize;
    let next_bits = next_len.trailing_zeros() as usize;
    let end = minor_bits
        .checked_add(next_bits)
        .ok_or("transpose axis shape")?;
    if end > claim.point.len() {
        return Err("transpose claim dimension");
    }
    let mut point = Vec::with_capacity(claim.point.len());
    point.extend_from_slice(&claim.point[minor_bits..end]);
    point.extend_from_slice(&claim.point[..minor_bits]);
    point.extend_from_slice(&claim.point[end..]);
    Ok(C {
        point,
        value: claim.value,
    })
}
/// Map a claim through adjacent power-of-two axes after lower coordinates.
/// The enclosing relation is responsible for checking padding.
pub fn swap_adjacent_axes(
    claim: &C,
    lower_variables: usize,
    first_len: usize,
    second_len: usize,
) -> Result<C, &'static str> {
    if !first_len.is_power_of_two() || !second_len.is_power_of_two() {
        return Err("transpose axis shape");
    }
    let first_bits = first_len.trailing_zeros() as usize;
    let second_bits = second_len.trailing_zeros() as usize;
    let middle = lower_variables
        .checked_add(first_bits)
        .ok_or("transpose axis shape")?;
    let end = middle
        .checked_add(second_bits)
        .ok_or("transpose axis shape")?;
    if end > claim.point.len() {
        return Err("transpose claim dimension");
    }
    let mut point = Vec::with_capacity(claim.point.len());
    point.extend_from_slice(&claim.point[..lower_variables]);
    point.extend_from_slice(&claim.point[middle..end]);
    point.extend_from_slice(&claim.point[lower_variables..middle]);
    point.extend_from_slice(&claim.point[end..]);
    Ok(C {
        point,
        value: claim.value,
    })
}
/// Route a [row, block*feature] slice evaluation to its source tensor
/// [batch, row, feature]. Source batch padding is included in `batches`.
pub fn blocked_axis_slice(
    claim: &C,
    feature: usize,
    rows: usize,
    batches: usize,
    block_batches: usize,
    block: usize,
) -> Result<C, &'static str> {
    if !feature.is_power_of_two()
        || !rows.is_power_of_two()
        || !batches.is_power_of_two()
        || !block_batches.is_power_of_two()
        || block_batches > batches
        || block >= batches / block_batches
    {
        return Err("blocked view shape");
    }
    let f = feature.trailing_zeros() as usize;
    let r = rows.trailing_zeros() as usize;
    let b = batches.trailing_zeros() as usize;
    let local = block_batches.trailing_zeros() as usize;
    if claim.point.len() != f + local + r {
        return Err("blocked view point");
    }
    let mut point = Vec::with_capacity(f + r + b);
    point.extend_from_slice(&claim.point[..f]);
    point.extend_from_slice(&claim.point[f + local..]);
    point.extend_from_slice(&claim.point[f..f + local]);
    for bit in 0..(b - local) {
        point.push(Scalar::new(((block >> bit) & 1) as u64));
    }
    Ok(C {
        point,
        value: claim.value,
    })
}
/// Authenticated openings for a collection of blocked tensor-view claims.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct BlockedOpenings {
    openings: Vec<zkie_core::pcs::whir::Opening>,
}
#[cfg(feature = "research-test-hooks")]
impl BlockedOpenings {
    pub fn research_omit_one(&mut self) {
        self.openings.pop();
    }
}
#[derive(Clone, Copy)]
pub struct BlockedLayout {
    pub feature: usize,
    pub rows: usize,
    pub batches: usize,
    pub block_batches: usize,
}
fn blocked_context(
    backend: &zkie_core::pcs::whir::Backend,
    root: &zkie_core::pcs::whir::Commitment,
    binding: &[u8],
    layout: BlockedLayout,
    block: usize,
    index: usize,
) -> Result<zkie_core::pcs::whir::Context, &'static str> {
    use zkie_core::Transcript;
    if binding.is_empty() {
        return Err("blocked opening binding");
    }
    let mut ctx = backend.context();
    ctx.append(b"zkie-blocked-view-opening-v1", binding);
    for v in [
        layout.feature,
        layout.rows,
        layout.batches,
        layout.block_batches,
        block,
        index,
    ] {
        ctx.append(b"dimension", &(v as u64).to_le_bytes());
    }
    backend
        .bind_commitment(root, &mut ctx)
        .map_err(|_| "blocked root")?;
    Ok(ctx)
}
pub fn prove_blocked_openings(
    backend: &zkie_core::pcs::whir::Backend,
    root: &zkie_core::pcs::whir::Commitment,
    data: &zkie_core::pcs::whir::ProverData,
    layout: BlockedLayout,
    claims: &[Vec<C>],
    binding: &[u8],
) -> Result<BlockedOpenings, &'static str> {
    if claims.len()
        > layout
            .batches
            .checked_div(layout.block_batches)
            .ok_or("blocked shape")?
    {
        return Err("blocked claims shape");
    }
    let mut openings = Vec::new();
    for (block, group) in claims.iter().enumerate() {
        for (i, claim) in group.iter().enumerate() {
            let mapped = blocked_axis_slice(
                claim,
                layout.feature,
                layout.rows,
                layout.batches,
                layout.block_batches,
                block,
            )?;
            if mapped.point.len() != backend.num_variables() {
                return Err("blocked backend shape");
            }
            let mut ctx = blocked_context(backend, root, binding, layout, block, i)?;
            let (opening, value) = super::whir_open(
                backend,
                crate::DataKind::Dynamic,
                root,
                data.clone(),
                &mapped.point,
                &mut ctx,
            )?;
            if value != mapped.value {
                return Err("blocked opening value");
            }
            openings.push(opening);
        }
    }
    Ok(BlockedOpenings { openings })
}
pub fn verify_blocked_openings(
    backend: &zkie_core::pcs::whir::Backend,
    root: &zkie_core::pcs::whir::Commitment,
    layout: BlockedLayout,
    claims: &[Vec<C>],
    binding: &[u8],
    proof: &BlockedOpenings,
) -> Result<(), &'static str> {
    if claims.len()
        > layout
            .batches
            .checked_div(layout.block_batches)
            .ok_or("blocked shape")?
        || claims.iter().map(Vec::len).sum::<usize>() != proof.openings.len()
    {
        return Err("blocked claims shape");
    }
    let mut openings = proof.openings.iter();
    for (block, group) in claims.iter().enumerate() {
        for (i, claim) in group.iter().enumerate() {
            let mapped = blocked_axis_slice(
                claim,
                layout.feature,
                layout.rows,
                layout.batches,
                layout.block_batches,
                block,
            )?;
            if mapped.point.len() != backend.num_variables() {
                return Err("blocked backend shape");
            }
            let mut ctx = blocked_context(backend, root, binding, layout, block, i)?;
            super::whir_verify(
                backend,
                crate::DataKind::Dynamic,
                root,
                &mapped.point,
                &mapped.value,
                openings.next().ok_or("blocked opening")?,
                &mut ctx,
            )?;
        }
    }
    Ok(())
}
pub struct SourceClaim {
    pub chunk: usize,
    pub claim: C,
}
struct Term {
    chunk: usize,
    point: Vec<Scalar>,
    weight: Scalar,
}
fn terms(l: Layout, c: &C) -> Result<Vec<Term>, &'static str> {
    if l.batches == 0
        || !l.tokens.is_power_of_two()
        || !l.features.is_power_of_two()
        || !l.source_chunk.is_power_of_two()
        || l.source_chunk < l.features
        || l.offset % l.features != 0
        || l.source_chunks == 0
    {
        return Err("view shape");
    }
    let f = l.features.trailing_zeros() as usize;
    let t = l.tokens.trailing_zeros() as usize;
    let h = l
        .batches
        .checked_next_power_of_two()
        .ok_or("view shape")?
        .trailing_zeros() as usize;
    let g = (l.source_chunk / l.features).trailing_zeros() as usize;
    if c.point.len() != f + t + h
        || l.offset
            .checked_add(l.batches.checked_mul(l.features).ok_or("view overflow")?)
            .ok_or("view overflow")?
            > l.source_chunks
                .checked_mul(l.source_chunk)
                .ok_or("view overflow")?
    {
        return Err("view point");
    }
    let hp = &c.point[f + t..];
    let mut start = 0;
    let mut result = Vec::new();
    while start < l.batches {
        let source = l.offset / l.features + start;
        let local = source % (1usize << g);
        let remain = l.batches - start;
        let mut block = 1usize;
        while block.checked_mul(2).is_some_and(|x| {
            x <= remain && start % x == 0 && local % x == 0 && local + x <= 1usize << g
        }) {
            block *= 2;
        }
        let bits = block.trailing_zeros() as usize;
        let mut weight = Scalar::new(1);
        for (bit, x) in hp.iter().enumerate().skip(bits) {
            weight *= if (start >> bit) & 1 == 0 {
                Scalar::new(1) - *x
            } else {
                *x
            };
        }
        let mut point = c.point[..f].to_vec();
        for bit in 0..g {
            point.push(if bit < bits {
                hp[bit]
            } else {
                Scalar::new(((local >> bit) & 1) as u64)
            });
        }
        point.extend_from_slice(&c.point[f..f + t]);
        result.push(Term {
            chunk: source >> g,
            point,
            weight,
        });
        start += block;
    }
    Ok(result)
}
fn eval(table: &[Scalar], point: &[Scalar]) -> Result<Scalar, &'static str> {
    if table.len() != 1usize.checked_shl(point.len() as u32).ok_or("view table")? {
        return Err("view table");
    }
    let mut a = table.to_vec();
    for r in point {
        a = a
            .chunks_exact(2)
            .map(|x| x[0] + *r * (x[1] - x[0]))
            .collect();
    }
    Ok(a[0])
}
pub fn prove(
    l: Layout,
    c: &C,
    tables: &[Vec<Scalar>],
) -> Result<(Proof, Vec<SourceClaim>), &'static str> {
    if tables.len() != l.source_chunks {
        return Err("view sources");
    }
    let plan = terms(l, c)?;
    let values = plan
        .iter()
        .map(|t| eval(&tables[t.chunk], &t.point))
        .collect::<Result<Vec<_>, _>>()?;
    let proof = Proof { values };
    let claims = verify(l, c, &proof)?;
    Ok((proof, claims))
}
pub fn verify(l: Layout, c: &C, p: &Proof) -> Result<Vec<SourceClaim>, &'static str> {
    let plan = terms(l, c)?;
    if plan.len() != p.values.len() {
        return Err("view proof shape");
    }
    let mut total = Scalar::new(0);
    let mut result = Vec::new();
    for (t, value) in plan.into_iter().zip(&p.values) {
        total += t.weight * *value;
        result.push(SourceClaim {
            chunk: t.chunk,
            claim: C {
                point: t.point,
                value: *value,
            },
        });
    }
    if total != c.value {
        return Err("view claim mismatch");
    }
    Ok(result)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn transpose_claim_preserves_evaluation_for_rectangular_axes() {
        // Source has minor feature axis 4, token axis 8 and two batches.
        let source: Vec<_> = (0..64).map(|i| Scalar::new((i * i + 7) as u64)).collect();
        let mut transposed = vec![Scalar::new(0); 64];
        for h in 0..2 {
            for t in 0..8 {
                for f in 0..4 {
                    transposed[t + 8 * (f + 4 * h)] = source[f + 4 * (t + 8 * h)];
                }
            }
        }
        let point: Vec<_> = (2..8).map(Scalar::new).collect();
        let claim = C {
            value: eval(&transposed, &point).unwrap(),
            point,
        };
        let source_claim = swap_minor_axes(&claim, 8, 4).unwrap();
        assert_eq!(
            eval(&source, &source_claim.point).unwrap(),
            source_claim.value
        );
        assert!(swap_minor_axes(&claim, 3, 4).is_err());
        assert!(swap_minor_axes(&claim, 128, 4).is_err());
    }
    #[test]
    fn transpose_heads_and_tokens_preserves_padded_mle() {
        for tokens in [16usize, 64, 512] {
            let mut source = vec![Scalar::new(0); 16 * tokens * 64];
            let mut dest = source.clone();
            for h in 0..12 {
                for t in 0..tokens {
                    for f in 0..64 {
                        let v = Scalar::new((h * 101 + t * 7 + f + 1) as u64);
                        source[f + 64 * (t + tokens * h)] = v;
                        dest[f + 64 * (h + 16 * t)] = v;
                    }
                }
            }
            let n = 6 + 4 + tokens.trailing_zeros() as usize;
            let claim = C {
                point: (0..n).map(|i| Scalar::new((i + 2) as u64)).collect(),
                value: Scalar::new(0),
            };
            let claim = C {
                value: eval(&dest, &claim.point).unwrap(),
                ..claim
            };
            let source_claim = swap_adjacent_axes(&claim, 6, 16, tokens).unwrap();
            assert_eq!(eval(&source, &source_claim.point).unwrap(), claim.value);
            assert!(swap_adjacent_axes(&claim, 6, 12, tokens).is_err());
            assert!(swap_adjacent_axes(&claim, n, 16, tokens).is_err());
        }
    }
    #[test]
    fn blocked_slice_maps_to_original_padded_tensor() {
        for rows in [16usize, 64, 512] {
            let mut source = vec![Scalar::new(0); 16 * rows * 64];
            for h in 0..12 {
                for t in 0..rows {
                    for f in 0..64 {
                        source[f + 64 * (t + rows * h)] =
                            Scalar::new((h * 19 + t * 7 + f + 1) as u64);
                    }
                }
            }
            for block in 0..4 {
                let mut chunk = vec![Scalar::new(0); rows * 256];
                for t in 0..rows {
                    for h in 0..4 {
                        for f in 0..64 {
                            chunk[f + 64 * (h + 4 * t)] =
                                source[f + 64 * (t + rows * (block * 4 + h))];
                        }
                    }
                }
                let n = 8 + rows.trailing_zeros() as usize;
                let point: Vec<_> = (0..n).map(|i| Scalar::new((i + 3) as u64)).collect();
                let claim = C {
                    value: eval(&chunk, &point).unwrap(),
                    point,
                };
                let mapped = blocked_axis_slice(&claim, 64, rows, 16, 4, block).unwrap();
                assert_eq!(eval(&source, &mapped.point).unwrap(), claim.value);
                let wrong = blocked_axis_slice(&claim, 64, rows, 16, 4, (block + 1) % 4).unwrap();
                assert_ne!(eval(&source, &wrong.point).unwrap(), claim.value);
                assert!(blocked_axis_slice(&claim, 64, rows, 16, 4, 4).is_err());
            }
        }
    }
    #[test]
    fn wrong_block_mapping_is_rejected_by_claim_merge() {
        use crate::{claim::merge, plan::execution::Slot};
        use zkie_core::pcs::whir::Parameters;
        let rows = 2usize;
        let source: Vec<_> = (0..16 * rows * 64)
            .map(|i| Scalar::new((i * i + 3 * i + 7) as u64))
            .collect();
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 11,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let point: Vec<_> = (2..11).map(Scalar::new).collect();
        let local = C {
            point,
            value: Scalar::new(0),
        };
        let mut good = blocked_axis_slice(&local, 64, rows, 16, 4, 0).unwrap();
        good.value = eval(&source, &good.point).unwrap();
        let mut bad = blocked_axis_slice(&local, 64, rows, 16, 4, 1).unwrap();
        bad.value = good.value;
        assert_ne!(eval(&source, &bad.point).unwrap(), bad.value);
        let claims = vec![good.clone(), good];
        let (_, proof) = merge::prove(&mut b.context(), Slot(4), &claims, &source).unwrap();
        assert!(merge::verify(&mut b.context(), Slot(4), &claims, &proof).is_ok());
        let changed = vec![bad, claims[1].clone()];
        assert!(merge::verify(&mut b.context(), Slot(4), &changed, &proof).is_err());
    }

    #[test]
    fn slices_across_chunks_and_padded_batches() {
        let l = Layout {
            batches: 12,
            tokens: 2,
            features: 4,
            source_chunk: 16,
            offset: 48,
            source_chunks: 6,
        };
        let tables: Vec<Vec<Scalar>> = (0..6)
            .map(|k| {
                (0..32)
                    .map(|i| Scalar::new((k * 101 + i * 3) as u64))
                    .collect()
            })
            .collect();
        let point: Vec<_> = (2..9).map(Scalar::new).collect();
        let mut view = vec![Scalar::new(0); 16 * 2 * 4];
        for h in 0..12 {
            for t in 0..2 {
                for f in 0..4 {
                    let col = l.offset + h * 4 + f;
                    view[f + 4 * (t + 2 * h)] = tables[col / 16][col % 16 + 16 * t];
                }
            }
        }
        let c = C {
            point: point.clone(),
            value: eval(&view, &point).unwrap(),
        };
        let (p, claims) = prove(l, &c, &tables).unwrap();
        assert_eq!(claims.len(), 3);
        assert_eq!(verify(l, &c, &p).unwrap().len(), 3);
        view[12 * 2 * 4] = Scalar::new(1);
        let wrong_padding = C {
            point: point.clone(),
            value: eval(&view, &point).unwrap(),
        };
        assert!(prove(l, &wrong_padding, &tables).is_err());
        let bad = C {
            value: c.value + Scalar::new(1),
            point,
        };
        assert!(verify(l, &bad, &p).is_err());
    }
}
