//! Small tensor-level node test. Full Model and real 64-token acceptance are separate.
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_graph::node::op_node::causal_softmax::{proof, CausalSoftmax, Config, Tables};
fn b(n: usize) -> Backend {
    Backend::new(Parameters {
        version: 1,
        num_variables: n,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap()
}
fn hex(s: &str) -> [u8; 32] {
    let mut out = [0; 32];
    for (i, c) in s.as_bytes().chunks_exact(2).enumerate() {
        out[i] = u8::from_str_radix(std::str::from_utf8(c).unwrap(), 16).unwrap();
    }
    out
}
fn read(dir: &str, f: u8) -> Vec<i64> {
    std::fs::read(format!("{dir}/exp-q{f}-q20.i64le"))
        .unwrap()
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}
fn signed(x: i64) -> Scalar {
    if x >= 0 {
        Scalar::new(x as u64)
    } else {
        Scalar::new(0) - Scalar::new(x.unsigned_abs())
    }
}
fn table_root(b: &Backend, t: &[i64]) -> zkie_core::pcs::whir::Commitment {
    let mut s: Vec<_> = t.iter().copied().map(signed).collect();
    s.resize(1 << b.num_variables(), Scalar::new(0));
    b.commit(&s, &mut b.context()).unwrap().0
}
#[test]
#[ignore = "requires generated real EXP tables"]
fn tensor_node_all_precisions() {
    let dir = std::env::var("ZKIE_SOFTMAX_NUMERIC").unwrap();
    let select = read(&dir, 14);
    let rows = b(5);
    let tensor = b(8);
    let selwide = b(19);
    let scores: Vec<i64> = (0..256)
        .map(|i| ((i * 13 % 65) as i64 - 32) * (1i64 << 45))
        .collect();
    let scalars: Vec<_> = scores.iter().copied().map(signed).collect();
    let (sr, sd) = tensor.commit(&scalars, &mut tensor.context()).unwrap();
    let mask: Vec<_> = (0..256)
        .map(|i| Scalar::new(u64::from(i % 8 <= i / 8 % 8)))
        .collect();
    let (mr, _) = tensor.commit(&mask, &mut tensor.context()).unwrap();
    let st = table_root(&selwide, &select);
    for (f, digest) in [
        (
            10,
            "7f1b0f9f0a5a24cb2c506f327245fa8b7e48e98a8369781f280b3a556420c089",
        ),
        (
            12,
            "d20aa4fefc144ce9a98b53a282376a6220f25c0c3b35d0cda6f2299752f57f70",
        ),
        (
            14,
            "8418ce9061aec687d30340410940565b60dce197c369d262dcba4c2c238d74b2",
        ),
    ] {
        let output = read(&dir, f);
        let outwide = b(f as usize + 5);
        let ot = table_root(&outwide, &output);
        let cfg = Config {
            heads: 4,
            tokens: 8,
            exp_fraction_bits: f,
            selection_table_sha256: hex(
                "8418ce9061aec687d30340410940565b60dce197c369d262dcba4c2c238d74b2",
            ),
            output_table_sha256: hex(digest),
        };
        let node = CausalSoftmax::new(cfg).unwrap();
        let expected = node
            .compute(
                &scores,
                Tables {
                    selection: &select,
                    output: &output,
                },
            )
            .unwrap()
            .0;
        let start = std::time::Instant::now();
        let (got, mask_root, p, _) = proof::prove(
            &node,
            &rows,
            &tensor,
            &selwide,
            &outwide,
            &scores,
            &sr,
            &sd,
            Tables {
                selection: &select,
                output: &output,
            },
            b"tensor-test",
        )
        .unwrap();
        eprintln!("q{f} tensor_prove={:?}", start.elapsed());
        assert_eq!(got, expected.0);
        assert!(mr == mask_root);
        let start = std::time::Instant::now();
        proof::verify(
            cfg,
            &rows,
            &tensor,
            &selwide,
            &outwide,
            &sr,
            &mr,
            &st,
            &ot,
            b"tensor-test",
            &p,
        )
        .unwrap();
        eprintln!("q{f} tensor_verify={:?}", start.elapsed());
        assert!(proof::verify(
            cfg, &rows, &tensor, &selwide, &outwide, &sr, &mr, &st, &ot, b"wrong", &p
        )
        .is_err());
        let mut bad = mask.clone();
        bad[1] = Scalar::new(1);
        let (br, _) = tensor.commit(&bad, &mut tensor.context()).unwrap();
        assert!(proof::verify(
            cfg,
            &rows,
            &tensor,
            &selwide,
            &outwide,
            &sr,
            &br,
            &st,
            &ot,
            b"tensor-test",
            &p
        )
        .is_err());
    }
}
