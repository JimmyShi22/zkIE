//! Graph claim routing adapter for the existing multipoint protocol.
use crate::{plan::execution::Slot, Claim};
pub use core::Proof;
use zkie_core::pcs::whir::{Context, Scalar};
use zkie_core::protocols::multipoint::{self as core, Evaluation};
type C = Claim<Vec<Scalar>, Scalar>;
fn evaluations(claims: &[C]) -> Vec<Evaluation> {
    claims
        .iter()
        .map(|c| Evaluation {
            point: c.point.clone(),
            value: c.value,
        })
        .collect()
}
/// The result remains pending and must be routed through its producer.
pub fn prove(
    ctx: &mut Context,
    slot: Slot,
    claims: &[C],
    table: &[Scalar],
) -> Result<(C, Proof), &'static str> {
    let (c, p) = core::prove(ctx, slot.0 as u64, &evaluations(claims), table)?;
    Ok((
        C {
            point: c.point,
            value: c.value,
        },
        p,
    ))
}
/// The result remains pending and must be routed through its producer.
pub fn verify(
    ctx: &mut Context,
    slot: Slot,
    claims: &[C],
    proof: &Proof,
) -> Result<C, &'static str> {
    let c = core::verify(ctx, slot.0 as u64, &evaluations(claims), proof)?;
    Ok(C {
        point: c.point,
        value: c.value,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    use zkie_core::pcs::whir::{Backend, Parameters};
    fn eval(table: &[Scalar], p: &[Scalar]) -> Scalar {
        table.iter().enumerate().fold(Scalar::new(0), |s, (i, v)| {
            let e = p.iter().enumerate().fold(Scalar::new(1), |w, (j, r)| {
                w * if (i >> j) & 1 == 0 {
                    Scalar::new(1) - *r
                } else {
                    *r
                }
            });
            s + *v * e
        })
    }
    #[test]
    fn merged_claim_matches_table_and_binds_inputs() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let table: Vec<_> = (0..256)
            .map(|i| Scalar::new((i * i + 7 * i) as u64))
            .collect();
        let points = [
            vec![Scalar::new(2); 8],
            vec![Scalar::new(3); 8],
            vec![Scalar::new(4); 8],
        ];
        let mut claims: Vec<_> = points
            .into_iter()
            .map(|point| C {
                value: eval(&table, &point),
                point,
            })
            .collect();
        let (merged, p) = prove(&mut b.context(), Slot(9), &claims, &table).unwrap();
        let got = verify(&mut b.context(), Slot(9), &claims, &p).unwrap();
        assert_eq!(got, merged);
        assert_eq!(got.value, eval(&table, &got.point));
        claims[1].value += Scalar::new(1);
        assert!(verify(&mut b.context(), Slot(9), &claims, &p).is_err());
    }
}
