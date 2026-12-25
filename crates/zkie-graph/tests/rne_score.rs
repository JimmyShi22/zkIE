use zkie_core::pcs::whir::{Backend, Commitment, Context, Opening, Parameters, ProverData, Scalar};
use zkie_core::protocols::opening::{OpeningBoundary, OpeningRole};
use zkie_core::{OpeningProver, OpeningVerifier};
use zkie_graph::node::op_node::causal_softmax::rne_score as rne;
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
fn negative_q51_rounding_ties_and_bounds() {
    for shift in [37u8, 39, 41] {
        let b = support::backend(Parameters {
            version: 1,
            num_variables: 5,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let half = 1i64 << (shift - 1);
        let cases = [
            0,
            -1,
            -half,
            -half - 1,
            -half + 1,
            -3 * half,
            -5 * half,
            -((1i64 << 61) + (1i64 << 55)),
        ];
        let z: Vec<_> = (0..32).map(|i| cases[i % cases.len()]).collect();
        let w = rne::compute(&z, shift).unwrap();
        assert_eq!(w.columns[1][2], 0);
        assert_eq!(w.columns[1][5], -2);
        assert_eq!(w.columns[1][6], -2);
        let (roots, data) = rne::commit_witness(&b, &w).unwrap();
        let proof = rne::prove(&Direct, &b, &roots, &data, &w, shift).unwrap();
        assert!(rne::verify(&Direct, &b, &roots, shift, &proof).is_ok());
        let mut changed = w.columns[0].clone();
        changed[0] = -1;
        let changed: Vec<_> = changed
            .iter()
            .map(|&v| zkie_core::protocols::range::signed(v))
            .collect();
        let (bad, _) = b.commit(&changed, &mut b.context()).unwrap();
        let mut wrong = rne::Roots {
            columns: roots.columns.clone(),
        };
        wrong.columns[0] = bad;
        assert!(rne::verify(&Direct, &b, &wrong, shift, &proof).is_err());
        let mut bad = rne::compute(&z, shift).unwrap();
        // −half = −1*scale + half; odd quotient is forbidden at a tie.
        for (col, value) in [
            (1, -1),
            (2, half),
            (3, -1),
            (4, 1),
            (5, 2 * half - 1),
            (6, -1),
            (7, 2 * half - 1),
            (8, -1),
        ] {
            bad.columns[col][2] = value;
        }
        let (br, bd) = rne::commit_witness(&b, &bad).unwrap();
        assert!(rne::prove(&Direct, &b, &br, &bd, &bad, shift).is_err());
    }
}

#[test]
#[ignore = "requires real score and C fixtures; large serial proof"]
fn real_q51_tensor_rne() {
    fn read(path: &std::path::Path) -> Vec<i64> {
        std::fs::read(path)
            .unwrap()
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }
    let score = read(std::path::Path::new(
        &std::env::var("ZKIE_SCORE_REFERENCE").unwrap(),
    ));
    let root = std::env::var("ZKIE_SOFTMAX_NUMERIC").unwrap();
    let c = read(&std::path::Path::new(&root).join("C-q51.i64le"));
    let bits: u8 = std::env::var("ZKIE_EXP_BITS").unwrap().parse().unwrap();
    let shift = 51 - bits;
    let mut z = vec![0i64; 1 << 16];
    for h in 0..12 {
        for i in 0..64 {
            for j in 0..=i {
                let at = (h * 64 + i) * 64 + j;
                z[at] = score[at].checked_sub(c[h * 64 + i]).unwrap();
            }
        }
    }
    let b = support::backend(Parameters {
        version: 1,
        num_variables: 16,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let w = rne::compute(&z, shift).unwrap();
    let (roots, data) = rne::commit_witness(&b, &w).unwrap();
    let t = std::time::Instant::now();
    let proof = rne::prove(&Direct, &b, &roots, &data, &w, shift).unwrap();
    eprintln!("rne_q{bits}_prove={:?} lanes={}", t.elapsed(), z.len());
    let t = std::time::Instant::now();
    rne::verify(&Direct, &b, &roots, shift, &proof).unwrap();
    eprintln!("rne_q{bits}_verify={:?}", t.elapsed());
}

mod support;
