use zkie_core::pcs::whir::{Backend, Commitment, Context, Opening, Parameters, ProverData, Scalar};
use zkie_core::protocols::arithmetic::bounded_max as max;
use zkie_core::protocols::opening::{OpeningBoundary, OpeningRole};
use zkie_core::{OpeningProver, OpeningVerifier};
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
        b.prove_opening(d, p, c).map_err(|_| "open")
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
fn max_proof_handles_q51_bounds_and_rejects_wrong_roots() {
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 5,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    for bits in [30, 60] {
        let bound = 1i64 << bits;
        let a: Vec<_> = (0..32).map(|i| [-bound, bound, 0, 1, -1][i % 5]).collect();
        let c: Vec<_> = (0..32).map(|i| [bound, -bound, 0, -1, 1][i % 5]).collect();
        let cfg = max::Config { bits };
        let w = max::compute(&a, &c, cfg).unwrap();
        assert_eq!(
            w.columns[max::OUTPUT],
            a.iter()
                .zip(&c)
                .map(|(&x, &y)| x.max(y))
                .collect::<Vec<_>>()
        );
        let (roots, data) = max::commit(&b, &w).unwrap();
        let proof = max::prove(&Direct, &b, cfg, &roots, &data, &w).unwrap();
        assert!(max::verify(&Direct, &b, cfg, &roots, &proof).is_ok());
        let mut bad = w.columns[max::OUTPUT].clone();
        bad[0] -= 1;
        let vals: Vec<_> = bad
            .iter()
            .copied()
            .map(zkie_core::protocols::range::signed)
            .collect();
        let (root, _) = b.commit(&vals, &mut b.context()).unwrap();
        let mut wrong = max::Roots {
            columns: roots.columns.clone(),
        };
        wrong.columns[max::OUTPUT] = root;
        assert!(max::verify(&Direct, &b, cfg, &wrong, &proof).is_err());
        let mut outside = a.clone();
        outside[0] = bound + 1;
        assert!(max::compute(&outside, &c, cfg).is_err());
    }
    assert!(max::compute(&[0, 0], &[0, 0], max::Config { bits: 61 }).is_err());
}

#[test]
#[ignore = "requires original 64-token score tensor; large serial proof"]
fn real_score_max_first_layer() {
    let raw = std::fs::read(std::env::var("ZKIE_SCORE_REFERENCE").unwrap()).unwrap();
    let score: Vec<_> = raw
        .chunks_exact(8)
        .map(|x| i64::from_le_bytes(x.try_into().unwrap()))
        .collect();
    assert_eq!(score.len(), 12 * 64 * 64);
    let bound = 1i64 << 60;
    let mut left = vec![-bound; 1 << 16];
    let mut right = left.clone();
    for h in 0..12 {
        for i in 0..64 {
            for j in 0..64 {
                let at = (h * 64 + i) * 64 + j;
                let base = j & !1;
                if base <= i {
                    left[at] = score[(h * 64 + i) * 64 + base];
                }
                if base + 1 <= i {
                    right[at] = score[(h * 64 + i) * 64 + base + 1];
                }
            }
        }
    }
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 16,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let cfg = max::Config { bits: 60 };
    let w = max::compute(&left, &right, cfg).unwrap();
    let (roots, data) = max::commit(&backend, &w).unwrap();
    let t = std::time::Instant::now();
    let proof = max::prove(&Direct, &backend, cfg, &roots, &data, &w).unwrap();
    eprintln!(
        "q51_max_first_layer_prove={:?} lanes={}",
        t.elapsed(),
        left.len()
    );
    let t = std::time::Instant::now();
    max::verify(&Direct, &backend, cfg, &roots, &proof).unwrap();
    eprintln!("q51_max_first_layer_verify={:?}", t.elapsed());
}

mod support;

#[test]
fn public_constant_max_proof_rejects_changed_constant_and_output() {
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 5,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    for constant in [-7, 0, 9] {
        let cfg = max::Config { bits: 5 };
        let a: Vec<_> = (0..32).map(|i| i as i64 - 16).collect();
        let right = vec![constant; 32];
        let w = max::compute(&a, &right, cfg).unwrap();
        let (roots, data) = max::commit_public_constant(&b, &w, cfg, constant).unwrap();
        let proof =
            max::prove_public_constant(&Direct, &b, cfg, constant, &roots, &data, &w).unwrap();
        max::verify_public_constant(&Direct, &b, cfg, constant, &roots, &proof).unwrap();
        assert!(
            max::verify_public_constant(&Direct, &b, cfg, constant + 1, &roots, &proof).is_err()
        );
        assert!(max::commit_public_constant(&b, &w, cfg, constant + 1).is_err());
    }
}

#[test]
fn authenticated_input_max_keeps_both_branches_and_output_binding() {
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 5,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let cfg = max::Config { bits: 8 };
    let input: Vec<_> = [-255, -1, 0, 1, 63, 64, 127, 128].repeat(4);
    let w = max::compute(&input, &[0; 32], cfg).unwrap();
    let (r, d) = max::commit_public_constant(&b, &w, cfg, 0).unwrap();
    let p =
        max::prove_public_constant_with_bound(&Direct, &b, cfg, 0, Some((-255, 128)), &r, &d, &w)
            .unwrap();
    max::verify_public_constant_with_bound(&Direct, &b, cfg, 0, Some((-255, 128)), &r, &p).unwrap();
    assert!(max::verify_public_constant(&Direct, &b, cfg, 0, &r, &p).is_err());
    assert!(
        max::verify_public_constant_with_bound(&Direct, &b, cfg, 0, Some((-257, 128)), &r, &p)
            .is_err()
    );
    assert_eq!(
        w.columns[max::OUTPUT],
        [0, 0, 0, 1, 63, 64, 127, 128].repeat(4)
    );
    let full = max::prove_public_constant(&Direct, &b, cfg, 0, &r, &d, &w).unwrap();
    max::verify_public_constant(&Direct, &b, cfg, 0, &r, &full).unwrap();
    assert!(max::verify_public_constant_with_bound(
        &Direct,
        &b,
        cfg,
        0,
        Some((-255, 128)),
        &r,
        &full
    )
    .is_err());
}
