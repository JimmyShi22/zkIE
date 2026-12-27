/// A claim is only a statement about an evaluation; it is not authenticated.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Claim<P, V> {
    pub point: P,
    pub value: V,
}

/// Algebraically transform `(r, v)` into `(r, scale * v)`.
/// The caller must independently establish and bind the exact relation
/// `target = scale * source` and the scale; this operation proves neither.
/// It is not valid for rounded, truncated or independently quantized data.
pub fn scale_claim_assuming_exact_relation<P: Clone, V: Clone + std::ops::Mul<Output = V>>(
    claim: &Claim<P, V>,
    scale: &V,
) -> Claim<P, V> {
    Claim {
        point: claim.point.clone(),
        value: scale.clone() * claim.value.clone(),
    }
}

/// Evaluates verifier-owned public data at the claim point. This is a terminal
/// consistency check, not a proof of the preceding computation relation.
pub fn check_public_terminal<P, V: PartialEq, E>(
    claim: &Claim<P, V>,
    evaluate_trusted_data: impl FnOnce(&P) -> Result<V, E>,
) -> Result<bool, E> {
    Ok(evaluate_trusted_data(&claim.point)? == claim.value)
}

#[cfg(test)]
mod public_terminal_tests {
    use super::*;

    // The coefficients belong to the verifier, never to the supplied claim.
    #[test]
    fn terminal_checks_claim_against_caller_owned_public_data() {
        let coefficients = [2_i64, 3, 1];
        let eval = |x: &i64| -> Result<i64, ()> {
            Ok(coefficients.iter().rev().fold(0, |acc, c| acc * x + c))
        };
        assert_eq!(
            check_public_terminal(
                &Claim {
                    point: 2,
                    value: 12
                },
                eval
            ),
            Ok(true)
        );
        assert_eq!(
            check_public_terminal(
                &Claim {
                    point: 2,
                    value: 13
                },
                eval
            ),
            Ok(false)
        );
        assert_eq!(
            check_public_terminal(
                &Claim {
                    point: 3,
                    value: 12
                },
                eval
            ),
            Ok(false)
        );
        assert_eq!(
            check_public_terminal(
                &Claim {
                    point: 2,
                    value: 12
                },
                |_| Err::<i64, _>("bad data")
            ),
            Err("bad data")
        );
    }
}

/// Independently evaluate a verifier-owned public table at the supplied claim
/// point. This helper does not authorize public termination for any ProofDAG,
/// authenticate private commitments, or verify a computation relation.
pub fn check_public_multilinear_terminal<F>(
    table: &[F],
    claim: &Claim<Vec<F>, F>,
) -> Result<bool, zkie_core::polynomial::multilinear::EvaluationError>
where
    F: zkie_core::polynomial::multilinear::Ring + PartialEq,
{
    check_public_terminal(claim, |point| {
        zkie_core::polynomial::multilinear::evaluate(table, point)
    })
}

#[cfg(test)]
mod public_multilinear_tests {
    use super::*;
    use std::ops::{Add, Mul, Sub};
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    struct F(u32); // Test fixture only, not a production field selection.
    impl Add for F {
        type Output = Self;
        fn add(self, rhs: Self) -> Self {
            F((self.0 + rhs.0) % 17)
        }
    }
    impl Sub for F {
        type Output = Self;
        fn sub(self, rhs: Self) -> Self {
            F((self.0 + 17 - rhs.0) % 17)
        }
    }
    impl Mul for F {
        type Output = Self;
        fn mul(self, rhs: Self) -> Self {
            F((self.0 * rhs.0) % 17)
        }
    }
    impl zkie_core::polynomial::multilinear::Ring for F {
        fn one() -> Self {
            F(1)
        }
    }
    #[test]
    fn exact_scaling_commutes_with_multilinear_evaluation() {
        let table = [F(1), F(2), F(4), F(8)];
        for scale in [F(0), F(1), F(3), F(16)] {
            let scaled_table: Vec<_> = table.iter().map(|value| scale * *value).collect();
            for point in [vec![F(0), F(0)], vec![F(1), F(1)], vec![F(2), F(3)]] {
                let value = zkie_core::polynomial::multilinear::evaluate(&table, &point).unwrap();
                let original = Claim {
                    point: point.clone(),
                    value,
                };
                let transformed = scale_claim_assuming_exact_relation(&original, &scale);
                assert_eq!(transformed.point, point);
                assert_eq!(
                    check_public_multilinear_terminal(&scaled_table, &transformed),
                    Ok(true)
                );
            }
        }
    }
    #[test]
    fn scale_does_not_authorize_a_nonmatching_target() {
        let original = Claim {
            point: vec![F(2), F(3)],
            value: F(13),
        };
        let transformed = scale_claim_assuming_exact_relation(&original, &F(3));
        let mut independently_modified_table = [F(3), F(6), F(12), F(7)];
        independently_modified_table[0] = F(4);
        assert_eq!(
            check_public_multilinear_terminal(&independently_modified_table, &transformed),
            Ok(false)
        );
    }
    #[test]
    fn evaluates_verifier_table_and_rejects_wrong_claim_or_shape() {
        let trusted = [F(1), F(2), F(4), F(8)];
        assert_eq!(
            check_public_multilinear_terminal(
                &trusted,
                &Claim {
                    point: vec![F(2), F(3)],
                    value: F(13)
                }
            ),
            Ok(true)
        );
        assert_eq!(
            check_public_multilinear_terminal(
                &trusted,
                &Claim {
                    point: vec![F(3), F(2)],
                    value: F(13)
                }
            ),
            Ok(false)
        );
        assert_eq!(
            check_public_multilinear_terminal(
                &trusted,
                &Claim {
                    point: vec![F(2), F(3)],
                    value: F(12)
                }
            ),
            Ok(false)
        );
        assert_eq!(
            check_public_multilinear_terminal(
                &trusted,
                &Claim {
                    point: vec![F(2)],
                    value: F(13)
                }
            ),
            Err(zkie_core::polynomial::multilinear::EvaluationError::InvalidTableLength)
        );
    }
}

/// A committed DataNode terminal configured by the verifier. The commitment
/// must have been bound according to the protocol before relevant challenges.
/// Virtual nodes do not have PCS commitments and are not represented here.
pub struct CommittedTerminal<C> {
    pub kind: CommittedKind,
    commitment: C,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CommittedKind {
    Static,
    Dynamic,
}

#[derive(Debug, Eq, PartialEq)]
pub enum TerminalError<E> {
    EmptyClaims,
    OpeningCountMismatch,
    OpeningRejected { index: usize, source: E },
}

impl<C> CommittedTerminal<C> {
    /// Construct only from a verifier-selected, protocol-bound commitment;
    /// merely receiving a root from a proof does not make it trusted.
    pub fn new(kind: CommittedKind, expected_commitment: C) -> Self {
        Self {
            kind,
            commitment: expected_commitment,
        }
    }

    /// Every expected claim comes from verifier-replayed and authenticated
    /// upstream logic. Openings are untrusted; this function does not replay
    /// transcripts, establish upstream claims, or check graph completeness.
    pub fn verify<V: zkie_core::OpeningVerifier<Commitment = C>>(
        &self,
        verifier: &V,
        expected_claims: &[Claim<V::Point, V::Value>],
        openings: &[V::Opening],
        context: &mut V::Context,
    ) -> Result<(), TerminalError<V::Error>> {
        if expected_claims.is_empty() {
            return Err(TerminalError::EmptyClaims);
        }
        if expected_claims.len() != openings.len() {
            return Err(TerminalError::OpeningCountMismatch);
        }
        for (index, (claim, opening)) in expected_claims.iter().zip(openings).enumerate() {
            verifier
                .verify_opening(
                    &self.commitment,
                    &claim.point,
                    &claim.value,
                    opening,
                    context,
                )
                .map_err(|source| TerminalError::OpeningRejected { index, source })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod committed_terminal_tests {
    use super::*;
    use std::cell::Cell;
    use std::ops::{Add, Mul, Sub};
    use zkie_core::OpeningVerifier;

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    struct F(u32); // Test-only F_17. The "commitment" below is the public table.
    impl Add for F {
        type Output = Self;
        fn add(self, rhs: Self) -> Self {
            F((self.0 + rhs.0) % 17)
        }
    }
    impl Sub for F {
        type Output = Self;
        fn sub(self, rhs: Self) -> Self {
            F((self.0 + 17 - rhs.0) % 17)
        }
    }
    impl Mul for F {
        type Output = Self;
        fn mul(self, rhs: Self) -> Self {
            F((self.0 * rhs.0) % 17)
        }
    }
    impl zkie_core::polynomial::multilinear::Ring for F {
        fn one() -> Self {
            F(1)
        }
    }

    // An actual transparent public-table check, not a cryptographic PCS.
    struct PublicTableVerifier {
        calls: Cell<usize>,
    }
    impl OpeningVerifier for PublicTableVerifier {
        type Commitment = Vec<F>;
        type Point = Vec<F>;
        type Value = F;
        type Opening = ();
        type Error = &'static str;
        type Context = ();
        fn verify_opening(
            &self,
            table: &Vec<F>,
            point: &Vec<F>,
            value: &F,
            _: &(),
            _: &mut (),
        ) -> Result<(), Self::Error> {
            self.calls.set(self.calls.get() + 1);
            let expected =
                zkie_core::polynomial::multilinear::evaluate(table, point).map_err(|_| "shape")?;
            if expected == *value {
                Ok(())
            } else {
                Err("mismatch")
            }
        }
    }
    fn claims() -> Vec<Claim<Vec<F>, F>> {
        vec![
            Claim {
                point: vec![F(2), F(3)],
                value: F(13),
            },
            Claim {
                point: vec![F(0), F(1)],
                value: F(4),
            },
        ]
    }
    #[test]
    fn committed_terminal_checks_every_verifier_claim_against_the_same_expected_root() {
        let verifier = PublicTableVerifier {
            calls: Cell::new(0),
        };
        for kind in [CommittedKind::Static, CommittedKind::Dynamic] {
            let terminal = CommittedTerminal::new(kind, vec![F(1), F(2), F(4), F(8)]);
            assert_eq!(
                terminal.verify(&verifier, &claims(), &[(), ()], &mut ()),
                Ok(())
            );
        }
        assert_eq!(verifier.calls.get(), 4);
        let other_root =
            CommittedTerminal::new(CommittedKind::Static, vec![F(1), F(2), F(5), F(8)]);
        assert_eq!(
            other_root.verify(&verifier, &claims(), &[(), ()], &mut ()),
            Err(TerminalError::OpeningRejected {
                index: 0,
                source: "mismatch"
            })
        );
    }
    #[test]
    fn committed_terminal_rejects_missing_extra_or_wrong_claims_and_openings() {
        let verifier = PublicTableVerifier {
            calls: Cell::new(0),
        };
        let terminal = CommittedTerminal::new(CommittedKind::Dynamic, vec![F(1), F(2), F(4), F(8)]);
        assert_eq!(
            terminal.verify(&verifier, &[], &[], &mut ()),
            Err(TerminalError::EmptyClaims)
        );
        assert_eq!(
            terminal.verify(&verifier, &claims(), &[()], &mut ()),
            Err(TerminalError::OpeningCountMismatch)
        );
        assert_eq!(
            terminal.verify(&verifier, &claims(), &[(), (), ()], &mut ()),
            Err(TerminalError::OpeningCountMismatch)
        );
        assert_eq!(verifier.calls.get(), 0);
        let mut wrong = claims();
        wrong[1].value = F(5);
        assert_eq!(
            terminal.verify(&verifier, &wrong, &[(), ()], &mut ()),
            Err(TerminalError::OpeningRejected {
                index: 1,
                source: "mismatch"
            })
        );
        let mut wrong = claims();
        wrong[0].point = vec![F(3), F(2)];
        assert_eq!(
            terminal.verify(&verifier, &wrong, &[(), ()], &mut ()),
            Err(TerminalError::OpeningRejected {
                index: 0,
                source: "mismatch"
            })
        );
    }
}

/// Fail-closed verification of one product-sum reduction and both terminal
/// openings. This is a component boundary, not a graph or model verifier.
/// The caller must select and bind both expected commitments, their roles,
/// the application statement and protocol/field configuration in `context`
/// before invoking this function. `expected_sum` is verifier-owned. The same
/// context is advanced through sumcheck and the two ordered openings; discard
/// it on failure. Neither commitment publication nor graph routing is implied.
#[derive(Debug, PartialEq, Eq)]
pub enum ProductTerminalError<E> {
    Reduction(zkie_core::protocols::sumcheck::product_sumcheck::Error),
    Opening { index: usize, source: E },
    ProductMismatch,
}

pub fn verify_product_sumcheck_terminals<F, V>(
    verifier: &V,
    expected_commitments: [&V::Commitment; 2],
    expected_sum: &F::Element,
    variables: usize,
    proof: &zkie_core::protocols::sumcheck::product_sumcheck::Proof<F::Element>,
    terminal_values: [&F::Element; 2],
    openings: [&V::Opening; 2],
    context: &mut V::Context,
) -> Result<(), ProductTerminalError<V::Error>>
where
    F: zkie_core::protocols::sumcheck::product_sumcheck::ProductField,
    V: zkie_core::OpeningVerifier<Point = Vec<F::Element>, Value = F::Element>,
    V::Context: zkie_core::Transcript<Challenge = F::Element>,
{
    let terminal = zkie_core::protocols::sumcheck::product_sumcheck::verify::<F, _>(
        variables,
        expected_sum,
        proof,
        context,
    )
    .map_err(ProductTerminalError::Reduction)?;
    for index in 0..2 {
        verifier
            .verify_opening(
                expected_commitments[index],
                &terminal.point,
                terminal_values[index],
                openings[index],
                context,
            )
            .map_err(|source| ProductTerminalError::Opening { index, source })?;
    }
    if F::mul(terminal_values[0], terminal_values[1]) != terminal.product {
        return Err(ProductTerminalError::ProductMismatch);
    }
    Ok(())
}

#[cfg(test)]
mod product_terminal_tests {
    use super::*;
    use std::cell::Cell;
    use zkie_core::{OpeningVerifier, Transcript};
    struct F;
    impl zkie_core::protocols::sumcheck::sumcheck::Field for F {
        type Element = u32;
        fn zero() -> u32 {
            0
        }
        fn add(a: &u32, b: &u32) -> u32 {
            (a + b) % 17
        }
        fn sub(a: &u32, b: &u32) -> u32 {
            (a + 17 - b) % 17
        }
        fn mul(a: &u32, b: &u32) -> u32 {
            (a * b) % 17
        }
        fn encode(a: &u32) -> Vec<u8> {
            a.to_le_bytes().to_vec()
        }
    }
    impl zkie_core::protocols::sumcheck::product_sumcheck::ProductField for F {
        fn inverse_two() -> u32 {
            9
        }
    }
    struct TestContext;
    impl Transcript for TestContext {
        type Challenge = u32;
        fn append(&mut self, _: &[u8], _: &[u8]) {}
        fn challenge(&mut self, _: &[u8]) -> u32 {
            2
        }
    }
    struct Open(Cell<usize>);
    impl OpeningVerifier for Open {
        type Commitment = u32;
        type Point = Vec<u32>;
        type Value = u32;
        type Opening = ();
        type Error = ();
        type Context = TestContext;
        fn verify_opening(
            &self,
            commitment: &u32,
            point: &Vec<u32>,
            value: &u32,
            _: &(),
            _: &mut TestContext,
        ) -> Result<(), ()> {
            self.0.set(self.0.get() + 1);
            if point.is_empty() && commitment == value {
                Ok(())
            } else {
                Err(())
            }
        }
    }
    #[test]
    fn requires_both_openings_and_their_product() {
        let v = Open(Cell::new(0));
        let proof = zkie_core::protocols::sumcheck::product_sumcheck::Proof { rounds: vec![] };
        let check = |sum, right| {
            verify_product_sumcheck_terminals::<F, _>(
                &v,
                [&2, &right],
                &sum,
                0,
                &proof,
                [&2, &3],
                [&(), &()],
                &mut TestContext,
            )
        };
        assert_eq!(check(6, 3), Ok(()));
        assert_eq!(v.0.get(), 2);
        assert_eq!(check(7, 3), Err(ProductTerminalError::ProductMismatch));
        assert_eq!(
            check(6, 4),
            Err(ProductTerminalError::Opening {
                index: 1,
                source: ()
            })
        );
        assert_eq!(v.0.get(), 6);
    }
}
