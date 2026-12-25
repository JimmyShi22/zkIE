//! Offline compute-only comparison. Does not prove the Softmax relation.
use std::path::Path;
use zkie_graph::node::op_node::causal_softmax::{CausalSoftmax, Config, Tables};
fn read(path: &Path) -> Vec<i64> {
    std::fs::read(path)
        .unwrap()
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}
fn hex(s: &str) -> [u8; 32] {
    let mut out = [0; 32];
    for (i, chunk) in s.as_bytes().chunks_exact(2).enumerate() {
        out[i] = u8::from_str_radix(std::str::from_utf8(chunk).unwrap(), 16).unwrap();
    }
    out
}
#[test]
#[ignore = "requires original score and offline reference artifacts"]
fn real_64_all_configs_match_independent_reference() {
    let root = std::env::var("ZKIE_SOFTMAX_NUMERIC").unwrap();
    let scores = read(Path::new(&std::env::var("ZKIE_SCORE_REFERENCE").unwrap()));
    let root = Path::new(&root);
    let selection = read(&root.join("exp-q14-q20.i64le"));
    let expected_c = read(&root.join("C-q51.i64le"));
    let common = hex("8418ce9061aec687d30340410940565b60dce197c369d262dcba4c2c238d74b2");
    for (bits, digest) in [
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
        let table = read(&root.join(format!("exp-q{bits}-q20.i64le")));
        let config = Config {
            heads: 12,
            tokens: 64,
            exp_fraction_bits: bits,
            selection_table_sha256: common,
            output_table_sha256: hex(digest),
        };
        let model = CausalSoftmax::new(config).unwrap();
        let (output, witness) = model
            .compute(
                &scores,
                Tables {
                    selection: &selection,
                    output: &table,
                },
            )
            .unwrap();
        assert_eq!(witness.c, expected_c);
        for head in 0..12 {
            for row in 0..64 {
                let r = head * 64 + row;
                let start = r * 64;
                let maximum = *scores[start..start + row + 1].iter().max().unwrap();
                assert_eq!(witness.maximum[r], maximum);
                assert_eq!(
                    witness.c[r],
                    maximum + i64::from(witness.offset[r]) * (1i64 << 37)
                );
                assert_eq!(
                    witness.selection_sum[r],
                    witness.selection_value[start..start + row + 1].iter().sum()
                );
                assert!(witness.selection_sum[r] <= 1 << 20);
                assert!(witness.selection_value[start + row + 1..start + 64]
                    .iter()
                    .all(|&v| v == 0));
                if witness.offset[r] == 0 {
                    assert_eq!(witness.previous_sum[r], None);
                } else {
                    assert_eq!(
                        witness.previous_sum[r].unwrap(),
                        witness.previous_value[start..start + row + 1].iter().sum()
                    );
                    assert!(witness.previous_sum[r].unwrap() > 1 << 20);
                }
            }
        }

        assert_eq!(output.0, read(&root.join(format!("P-q{bits}-q20.i64le"))));
        let mut changed = table.clone();
        changed[0] = 1;
        assert!(model
            .compute(
                &scores,
                Tables {
                    selection: &selection,
                    output: &changed
                }
            )
            .is_err());
        assert!(model
            .compute(
                &scores[..scores.len() - 1],
                Tables {
                    selection: &selection,
                    output: &table
                }
            )
            .is_err());
        let mut masked = scores.clone();
        for h in 0..12 {
            for i in 0..64 {
                for j in i + 1..64 {
                    masked[(h * 64 + i) * 64 + j] = 1 << 50;
                }
            }
        }
        assert_eq!(
            model
                .compute(
                    &masked,
                    Tables {
                        selection: &selection,
                        output: &table
                    }
                )
                .unwrap(),
            (output, witness)
        );
        eprintln!(
            "q{bits}: matched=49152 c_rows=768 masked=24192; corrupted_table_and_shape=rejected"
        );
    }
}
