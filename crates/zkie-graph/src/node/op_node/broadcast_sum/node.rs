use crate::node::support::*;

/// Sum a 256-element field vector and broadcast the result to all positions.
/// This proves a Goldilocks relation only: it does not establish an integer
/// range, absence of wraparound, or a floating-point rounding relation.
pub struct BroadcastSum {
    pub out: Slot,
    pub input: Slot,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct BroadcastSumProof {
    pub(crate) reduction: zkie_core::protocols::sumcheck::sumcheck::Proof<Scalar>,
}
impl Relation for BroadcastSum {
    fn kind(&self) -> NodeKind {
        NodeKind::Op
    }
    fn output(&self) -> Slot {
        self.out
    }
    fn inputs(&self) -> Vec<Slot> {
        vec![self.input]
    }
    fn numeric_version(&self) -> Option<&'static [u8]> {
        Some(b"broadcast-field-sum-256-v1")
    }
    fn bind(&self, c: &mut Context) {
        c.append(b"node-type", b"broadcast-field-sum-256-v1");
    }
    fn compute(&self, s: &mut ComputeState) -> Result<(), &'static str> {
        let input = s.input(self.input)?;
        if input.len() != 256 {
            return Err("sum shape");
        }
        let sum = input.iter().fold(Scalar::new(0), |a, x| a + *x);
        s.output(self.out, vec![sum; 256])
    }
    fn prove(&self, s: &mut State<'_>) -> Result<Item, &'static str> {
        let claim = s.take(self.out)?;
        let input = s.table(self.input)?.to_vec();
        if input.len() != 256 || claim.point.len() != 8 {
            return Err("sum shape");
        }
        let (sum, reduction, end) =
            zkie_core::protocols::sumcheck::sumcheck::prove::<F, Context>(&input, s.transcript()?)
                .map_err(|_| "sum prove")?;
        if sum != claim.value {
            return Err("sum output");
        }
        s.put(
            self.input,
            C {
                point: end.point,
                value: end.value,
            },
        )?;
        Ok(Rc::new(BroadcastSumProof { reduction }))
    }
    fn verify(&self, s: &mut State<'_>, proof: &dyn Any) -> Result<(), &'static str> {
        let p = proof
            .downcast_ref::<BroadcastSumProof>()
            .ok_or("sum proof")?;
        let claim = s.take(self.out)?;
        if claim.point.len() != 8 {
            return Err("sum shape");
        }
        let end = zkie_core::protocols::sumcheck::sumcheck::verify::<F, Context>(
            8,
            &claim.value,
            &p.reduction,
            s.transcript()?,
        )
        .map_err(|_| "sum verify")?;
        s.put(
            self.input,
            C {
                point: end.point,
                value: end.value,
            },
        )
    }
}
