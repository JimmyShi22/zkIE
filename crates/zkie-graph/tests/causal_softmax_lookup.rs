//! Lookup component tests; not a complete Softmax model proof.
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_graph::node::op_node::causal_softmax::lookup::{prove_lookup, verify_lookup};
fn backend(n: usize) -> Backend {
    support::backend(Parameters {
        version: 1,
        num_variables: n,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap()
}
fn round(x: i64, shift: u8) -> i64 {
    let d = 1i64 << shift;
    let q = x.div_euclid(d);
    let r = x.rem_euclid(d);
    q + i64::from(r >= d / 2)
}
#[test]
#[ignore = "requires generated real EXP tables"]
fn three_precision_real_tables_and_boundaries() {
    let dir = std::env::var("ZKIE_SOFTMAX_NUMERIC").unwrap();
    let small = backend(5);
    for f in [10u8, 12, 14] {
        let bytes = std::fs::read(format!("{dir}/exp-q{f}-q20.i64le")).unwrap();
        let table: Vec<i64> = bytes
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let wide = backend((table.len().next_power_of_two()).trailing_zeros() as usize);
        let unit = 1i64 << (51 - f);
        let cutoff = 16i64 << f;
        let zero_cut = match f {
            10 => -14906,
            12 => -59622,
            14 => -238487,
            _ => unreachable!(),
        };
        assert_eq!(table[(cutoff + zero_cut - 1) as usize], 0);
        assert_eq!(table[(cutoff + zero_cut) as usize], 0);
        assert!(table[(cutoff + zero_cut + 1) as usize] > 0);
        let cases = [
            zero_cut * unit - unit,
            zero_cut * unit,
            zero_cut * unit + unit,
            0,
            -unit / 2,
            -3 * unit / 2,
            -cutoff * unit,
            -cutoff * unit - unit / 2,
            -(cutoff + 1) * unit,
            -(1i64 << 60),
            -((1i64 << 61) + (1i64 << 55)),
        ];
        let inputs: Vec<_> = (0..32).map(|i| cases[i % cases.len()]).collect();
        let (output, proof, _witness) = prove_lookup(
            &small,
            &wide,
            f,
            16,
            zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,
            &inputs,
            &table,
            b"fixture-1",
        )
        .unwrap();
        let mut t: Vec<_> = table.iter().map(|&x| Scalar::new(x as u64)).collect();
        t.resize(1 << wide.num_variables(), Scalar::new(0));
        let (expected, _) = wide.commit(&t, &mut wide.context()).unwrap();
        verify_lookup(
            &small,
            &wide,
            f,
            16,
            zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,
            &expected,
            b"fixture-1",
            &proof,
        )
        .unwrap();
        assert!(verify_lookup(
            &small,
            &wide,
            f,
            16,
            zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,
            &expected,
            b"wrong",
            &proof
        )
        .is_err());
        t[0] = Scalar::new(1);
        let (wrong, _) = wide.commit(&t, &mut wide.context()).unwrap();
        assert!(verify_lookup(
            &small,
            &wide,
            f,
            16,
            zkie_core::protocols::division::constant_floor::Rounding::NearestTiesPositiveInfinity,
            &wrong,
            b"fixture-1",
            &proof
        )
        .is_err());
        for (x, y) in inputs.iter().zip(output) {
            let index = (round(*x, 51 - f) + cutoff).max(0) as usize;
            assert_eq!(y, table[index]);
        }
        assert!(proof.input_root().is_some());
        eprintln!(
            "q{f} real table: round/clamp/lookup component accepted; wrong binding/table rejected"
        );
    }
}

mod support;

#[test]
fn joint_relation_precisions_and_valid_table_rows() {
    use zkie_core::protocols::division::constant_floor::Rounding;
    use zkie_graph::node::op_node::causal_softmax::lookup::prove_lookup_reusing_table_precision;
    let small = backend(5);
    for f in [10u8, 12, 14] {
        let k = 12i64 << f;
        let a = 1i64 << (51 - f);
        let table: Vec<i64> = (0..=k)
            .map(|i| {
                ((1u64 << 15) as f64 * ((i - k) as f64 / (1u64 << f) as f64).exp())
                    .round_ties_even() as i64
            })
            .collect();
        assert_eq!(table[0], 0);
        let wide = backend(table.len().next_power_of_two().trailing_zeros() as usize);
        let mut values: Vec<_> = table
            .iter()
            .copied()
            .map(zkie_core::protocols::range::signed)
            .collect();
        values.resize(1 << wide.num_variables(), Scalar::new(0));
        let (tr, td) = wide.commit(&values, &mut wide.context()).unwrap();
        let cases = [
            0,
            -1,
            -a / 2,
            -a / 2 - 1,
            -a * k - a / 2,
            -a * k - a / 2 - 1,
            -((1i64 << 61) + (1i64 << 55)),
            -a * k + 1,
        ];
        let delta: Vec<_> = (0..32).map(|i| cases[i % cases.len()]).collect();
        let (output, p, _) = prove_lookup_reusing_table_precision(
            &small,
            &wide,
            f,
            12,
            Rounding::NearestTiesPositiveInfinity,
            15,
            &delta,
            &table,
            &tr,
            &td,
            b"valid-prefix",
        )
        .unwrap();
        verify_lookup(
            &small,
            &wide,
            f,
            12,
            Rounding::NearestTiesPositiveInfinity,
            &tr,
            b"valid-prefix",
            &p,
        )
        .unwrap();
        for (&x, &y) in delta.iter().zip(&output) {
            let i = (round(x, 51 - f) + k).max(0) as usize;
            assert!(i < table.len());
            assert_eq!(y, table[i]);
        }
        assert!(verify_lookup(
            &small,
            &wide,
            f,
            12,
            Rounding::Floor,
            &tr,
            b"valid-prefix",
            &p
        )
        .is_err());
        assert!(verify_lookup(
            &small,
            &wide,
            f,
            12,
            Rounding::NearestTiesPositiveInfinity,
            &tr,
            b"other",
            &p
        )
        .is_err());
        #[cfg(feature = "research-test-hooks")]
        {
            let mut wrong = p;
            wrong.research_wrong_tail_binding();
            assert!(verify_lookup(
                &small,
                &wide,
                f,
                12,
                Rounding::NearestTiesPositiveInfinity,
                &tr,
                b"valid-prefix",
                &wrong
            )
            .is_err());
        }
    }
}
