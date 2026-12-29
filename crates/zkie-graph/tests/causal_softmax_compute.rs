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
            score_fraction_bits: 51, score_bound_bits: 60, c_extra: 1i64 << 55,
            range_chunk_bits: 0,
            exp_fraction_bits: bits,
            probability_fraction_bits: 20,
            rounding: zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,            exp_clip_magnitude: 16,
            normalization_tolerance: Config::recommended_tolerance(bits).unwrap(),
            probability_error_budget: Config::required_error_budget(
                bits,
                Config::recommended_tolerance(bits).unwrap(),
            )
            .unwrap(),
            output_table_sha256: hex(digest),
        };
        let model = CausalSoftmax::new(config).unwrap();
        let (output, witness) = model.compute(&scores, Tables { output: &table }).unwrap();
        assert_eq!(witness.c, read(&root.join(format!("C-q{bits}-q51.i64le"))));

        assert_eq!(output.0, read(&root.join(format!("P-q{bits}-q20.i64le"))));
        let mut changed = table.clone();
        changed[0] = 1;
        assert!(model.compute(&scores, Tables { output: &changed }).is_err());
        assert!(model
            .compute(&scores[..scores.len() - 1], Tables { output: &table })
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
            model.compute(&masked, Tables { output: &table }).unwrap(),
            (output, witness)
        );
        eprintln!(
            "q{bits}: matched=49152 c_rows=768 masked=24192; corrupted_table_and_shape=rejected"
        );
    }
}

#[test]
#[ignore = "requires pinned authenticated EXP tables"]
fn clipped_zero_tail_preserves_compute_across_buckets() {
    use sha2::{Digest, Sha256};
    let old = read(Path::new(&std::env::var("ZKIE_SOFTMAX_TABLE").unwrap()));
    assert_eq!(old.len(), 262145);
    assert!(old[..=65536].iter().all(|x| *x == 0));
    let new = old[65536..].to_vec();
    let hash = |t: &[i64]| {
        let mut h = Sha256::new();
        for x in t {
            h.update(x.to_le_bytes());
        }
        <[u8; 32]>::from(h.finalize())
    };
    for tokens in [16, 64, 512] {
        let tolerance = Config::recommended_tolerance_for_precision(14, 15, tokens).unwrap();
        let cfg=Config{heads:1,tokens,score_fraction_bits:51,score_bound_bits:60,c_extra:1i64<<55,range_chunk_bits:0,exp_fraction_bits:14,probability_fraction_bits:15,rounding:zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,exp_clip_magnitude:16,normalization_tolerance:tolerance,probability_error_budget:Config::required_error_budget_for_precision(14,15,tolerance,tokens).unwrap(),output_table_sha256:hash(&old)};
        let old_node = CausalSoftmax::new(cfg).unwrap();
        let new_node = CausalSoftmax::new(Config {
            exp_clip_magnitude: 12,
            output_table_sha256: hash(&new),
            ..cfg
        })
        .unwrap();
        let scores: Vec<_> = (0..tokens * tokens)
            .map(|i| -((i % 29) as i64) * (1i64 << 51))
            .collect();
        let (a, aw) = old_node.compute(&scores, Tables { output: &old }).unwrap();
        let (b, bw) = new_node.compute(&scores, Tables { output: &new }).unwrap();
        assert_eq!(a, b);
        assert_eq!(aw.c, bw.c);
        assert_eq!(aw.output_index, bw.output_index);
        assert!(new_node.validate_tables(Tables { output: &old }).is_err());
        println!("clip12 T{tokens}: outputs, C, grid indices identical; wrong table rejected");
    }
    let dir = std::env::var("ZKIE_SOFTMAX_NUMERIC").unwrap();
    for bits in [10u8, 12, 14] {
        let t = read(&Path::new(&dir).join(format!("exp-q{bits}-q20.i64le")));
        let cut = 4usize << bits;
        assert!(t[cut] > 0);
        let short = &t[cut..];
        let tolerance = Config::recommended_tolerance(bits).unwrap();
        let node=CausalSoftmax::new(Config{heads:1,tokens:64,score_fraction_bits:51,score_bound_bits:60,c_extra:1i64<<55,range_chunk_bits:0,exp_fraction_bits:bits,probability_fraction_bits:20,rounding:zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,exp_clip_magnitude:12,normalization_tolerance:tolerance,probability_error_budget:Config::required_error_budget(bits,tolerance).unwrap(),output_table_sha256:hash(short)}).unwrap();
        assert!(node.validate_tables(Tables { output: short }).is_err());
        println!("Q{bits}/Q20 clip12 rejected: endpoint nonzero; legacy16 retained");
    }
}
