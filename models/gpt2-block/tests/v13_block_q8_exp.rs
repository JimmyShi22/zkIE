use zkie_gpt2_block::numeric::run;
use zkie_graph::node::op_node::exponential::relation as exp;

fn inputs(seed: u64) -> (Vec<i64>, Vec<i64>) {
    let trace = run(seed).unwrap();
    let mut z = Vec::new();
    let mut terms = Vec::new();
    for row in trace.attention_rows {
        for (score, term) in row.scores.into_iter().zip(row.terms) {
            z.push(i64::try_from(score - row.maximum).unwrap());
            terms.push(i64::try_from(term).unwrap());
        }
    }
    (z, terms)
}
#[test]
fn sampled_attention_rows_match_fixed_exp_component() {
    let table = exp::static_table();
    for seed in 0..100 {
        let (mut z, expected) = inputs(seed);
        let len = z.len();
        assert_eq!(len, 12);
        z.resize(256, 0);
        let witness = exp::prepare(&z, &table).unwrap();
        assert_eq!(&witness.output[..len], &expected);
    }
}
#[test]
fn recorded_attention_rows_have_standalone_exp_proof() {
    use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
    fn signed(x: i64) -> Scalar {
        if x >= 0 {
            Scalar::new(x as u64)
        } else {
            Scalar::new(0) - Scalar::new(x.unsigned_abs())
        }
    }
    let backend = support::backend(Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    })
    .unwrap();
    let table = exp::static_table();
    let (mut z, expected) = inputs(7);
    let len = z.len();
    z.resize(256, 0);
    let witness = exp::prepare(&z, &table).unwrap();
    assert_eq!(&witness.output[..len], &expected);
    let zv: Vec<_> = z.iter().map(|&x| signed(x)).collect();
    let tv: Vec<_> = witness.output.iter().map(|&x| signed(x)).collect();
    let sv: Vec<_> = table.iter().copied().map(Scalar::new).collect();
    let (zr, zd) = backend.commit(&zv, &mut backend.context()).unwrap();
    let (tr, td) = backend.commit(&tv, &mut backend.context()).unwrap();
    let (sr, sd) = backend.commit(&sv, &mut backend.context()).unwrap();
    let statement = exp::Statement {
        z: zr,
        output: tr,
        table: sr,
    };
    let data = exp::Data {
        z: zd,
        output: td,
        table: sd,
    };
    let proof = exp::prove(&backend, &statement, &data, &table, &witness).unwrap();
    exp::verify(&backend, &statement, &proof).unwrap();
}

mod support;
