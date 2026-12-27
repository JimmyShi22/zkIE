use zkie_core::pcs::whir::Parameters;
use zkie_engine::Model;
use zkie_poc_arithmetic::model::{
    AddConfig, Arithmetic, ArithmeticConfig, FixedPrecision, Input, MulConfig, Op, Output,
    Statement,
};

use std::{cell::Cell, rc::Rc};
use zkie_engine::scheduler::{Scheduler, Sequential};
use zkie_graph::{plan::execution::DispatchError, Graph, NodeId, NodeKind};
struct Counting(Rc<Cell<usize>>);
impl Scheduler<DispatchError<&'static str>> for Counting {
    fn execute(
        &self,
        g: &Graph,
        o: &[NodeId],
        n: &mut dyn FnMut(NodeId, NodeKind) -> Result<(), DispatchError<&'static str>>,
    ) -> Result<(), zkie_engine::scheduler::serial::Error<DispatchError<&'static str>>> {
        self.0.set(self.0.get() + 1);
        Sequential.execute(g, o, n)
    }
}
fn cfg(bits: u8, fraction: u8) -> ArithmeticConfig {
    let input = FixedPrecision {
        total_bits: bits,
        fraction_bits: fraction,
    };
    ArithmeticConfig {
        add: Some(AddConfig { input }),
        mul: MulConfig {
            input,
            weight: input,
        },
    }
}
#[test]
fn independent_precision_instances_are_bound_and_execute() {
    let p = Parameters {
        version: 1,
        num_variables: 8,
        security_bits: 32,
        pow_bits: 10,
    };
    let mut dags = Vec::new();
    for (bits, f) in [(9, 4), (13, 6)] {
        let mut config = cfg(bits, f);
        let wf = f + 1;
        config.mul.weight.fraction_bits = wf;
        let w = vec![1u64 << (wf - 1); 256];
        let input = Input {
            a: vec![1u64 << f; 256],
            b: vec![1u64 << (f - 1); 256],
        };
        let calls = Rc::new(Cell::new(0));
        let model = Arithmetic::new_with_config(p, Op::AddMul, w.clone(), config)
            .unwrap()
            .with_scheduler(Box::new(Counting(calls.clone())));
        let c = model.commit().unwrap();
        dags.push(c.dag_id());
        let ctx = model.inference(&input, &c).unwrap();
        let (out, proof) = model.prove(&input, &c, Some(&ctx)).unwrap();
        assert_eq!(calls.get(), 2);
        assert_eq!(out, Output(vec![3u64 << (f + wf - 2); 256]));
        let verifier =
            Arithmetic::new_verifier_with_config(p, Op::AddMul, w.clone(), config, c.dag_id())
                .unwrap();
        let stmt = Statement {
            input: input.clone(),
            output: out,
        };
        assert!(verifier.verify(&stmt, &c.public(), &proof).is_ok());
        let other = cfg(13, 6);
        if config != other {
            let wrong =
                Arithmetic::new_verifier_with_config(p, Op::AddMul, w, other, c.dag_id()).unwrap();
            assert!(wrong.verify(&stmt, &c.public(), &proof).is_err());
        }
        let mut bad = input;
        bad.a[0] = 1u64 << (bits - 1);
        assert!(model.inference(&bad, &c).is_err());
    }
    assert_ne!(dags[0], dags[1]);
    let w = vec![0; 256];
    assert!(Arithmetic::new_with_config(
        p,
        Op::AddMul,
        w.clone(),
        ArithmeticConfig {
            add: None,
            ..cfg(9, 4)
        }
    )
    .is_err());
    let mut incompatible = cfg(9, 4);
    incompatible.add = Some(AddConfig {
        input: FixedPrecision {
            total_bits: 9,
            fraction_bits: 3,
        },
    });
    assert!(Arithmetic::new_with_config(p, Op::AddMul, w.clone(), incompatible).is_err());
    assert!(Arithmetic::new_with_config(p, Op::AddMul, w, cfg(64, 4)).is_err());
}
