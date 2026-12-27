//! Split a native feature-axis evaluation into contiguous chunk evaluations.
//! Values returned by the prover remain mandatory upstream obligations.
use crate::Claim;
use zkie_core::pcs::whir::Scalar;
type C = Claim<Vec<Scalar>, Scalar>;
pub fn split(
    claim: &C,
    tokens: usize,
    features: usize,
    width: usize,
    values: &[Scalar],
) -> Result<Vec<C>, &'static str> {
    if !tokens.is_power_of_two()
        || features == 0
        || !width.is_power_of_two()
        || width > features.next_power_of_two()
        || values.len() != features.div_ceil(width)
    {
        return Err("chunk claim shape");
    }
    let low = width.trailing_zeros() as usize;
    let high = features.next_power_of_two().trailing_zeros() as usize - low;
    if claim.point.len() != low + high + tokens.trailing_zeros() as usize {
        return Err("chunk claim point");
    }
    let mut reconstructed = Scalar::new(0);
    let mut out = Vec::new();
    for (chunk, &value) in values.iter().enumerate() {
        let mut weight = Scalar::new(1);
        for (axis, &r) in claim.point[low..low + high].iter().enumerate() {
            weight *= if (chunk >> axis) & 1 == 1 {
                r
            } else {
                Scalar::new(1) - r
            };
        }
        reconstructed += weight * value;
        let mut point = claim.point[..low].to_vec();
        point.extend_from_slice(&claim.point[low + high..]);
        out.push(C { point, value });
    }
    if reconstructed != claim.value {
        return Err("chunk claim value");
    }
    Ok(out)
}
pub fn evaluate(
    values: &[i64],
    claim: &C,
    tokens: usize,
    features: usize,
    width: usize,
) -> Result<Vec<Scalar>, &'static str> {
    if values.len() != tokens * features
        || !width.is_power_of_two()
        || width > features.next_power_of_two()
    {
        return Err("chunk values shape");
    }
    let low = width.trailing_zeros() as usize;
    let high = features.next_power_of_two().trailing_zeros() as usize - low;
    if claim.point.len() != low + high + tokens.trailing_zeros() as usize {
        return Err("chunk values point");
    }
    let mut point = claim.point[..low].to_vec();
    point.extend_from_slice(&claim.point[low + high..]);
    let out = (0..features.div_ceil(width))
        .map(|chunk| {
            zkie_core::protocols::tensor::public::evaluate(&point, |i| {
                let row = i / width;
                let col = chunk * width + i % width;
                if col < features {
                    zkie_core::protocols::range::signed(values[row * features + col])
                } else {
                    Scalar::new(0)
                }
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    split(claim, tokens, features, width, &out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn chunk_mapping_handles_native_padding_and_rejects_missing_or_wrong_branch() {
        for (tokens, features, width) in [
            (16usize, 768usize, 256usize),
            (64, 768, 256),
            (512, 768, 512),
        ] {
            let values: Vec<_> = (0..tokens * features).map(|i| i as i64 % 97 - 48).collect();
            let bits = (tokens * features.next_power_of_two()).trailing_zeros() as usize;
            let point: Vec<_> = (0..bits).map(|i| Scalar::new(i as u64 + 2)).collect();
            let value = zkie_core::protocols::tensor::public::evaluate(&point, |i| {
                let col = i % features.next_power_of_two();
                let row = i / features.next_power_of_two();
                if col < features {
                    zkie_core::protocols::range::signed(values[row * features + col])
                } else {
                    Scalar::new(0)
                }
            })
            .unwrap();
            let claim = C { point, value };
            let mut entries = evaluate(&values, &claim, tokens, features, width).unwrap();
            assert!(split(&claim, tokens, features, width, &entries).is_ok());
            let first = entries[0];
            entries[0] += Scalar::new(1);
            assert!(split(&claim, tokens, features, width, &entries).is_err());
            entries[0] = first;
            entries.pop();
            assert!(split(&claim, tokens, features, width, &entries).is_err());
        }
    }
}
