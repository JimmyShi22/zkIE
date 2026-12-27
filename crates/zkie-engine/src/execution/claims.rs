//! Request-scoped collection and reduction of claims belonging to DataNodes.
//! The returned claim remains an obligation to its producer or terminal.
use std::collections::HashMap;
use zkie_core::{
    pcs::whir::{Backend, Scalar},
    Transcript,
};
use zkie_graph::{claim::merge, plan::execution::Slot, Claim, NodeId};
type C = Claim<Vec<Scalar>, Scalar>;
#[cfg(feature = "claim-diagnostics")]
pub mod diagnostics;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PolynomialKey {
    pub node: NodeId,
    pub chunk: usize,
}
#[derive(Default)]
pub struct Collector {
    pending: HashMap<PolynomialKey, Vec<C>>,
}
impl Collector {
    pub fn push(&mut self, node: PolynomialKey, claim: C) {
        self.pending.entry(node).or_default().push(claim);
    }
    pub fn take(&mut self, node: PolynomialKey) -> Result<Vec<C>, &'static str> {
        self.pending
            .remove(&node)
            .filter(|v| !v.is_empty())
            .ok_or("no pending claims")
    }
    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }
}
#[derive(serde::Serialize, serde::Deserialize)]
pub enum Reduction {
    Direct,
    Merged(merge::Proof),
}
fn context(b: &Backend, binding: &[u8]) -> Result<zkie_core::pcs::whir::Context, &'static str> {
    if binding.is_empty() {
        return Err("claim binding");
    }
    let mut c = b.context();
    c.append(b"zkie-engine-claim-reduction-v1", binding);
    Ok(c)
}
pub fn prove(
    b: &Backend,
    binding: &[u8],
    node: PolynomialKey,
    claims: &[C],
    table: &[Scalar],
) -> Result<(C, Reduction), &'static str> {
    #[cfg(feature = "claim-diagnostics")]
    diagnostics::record(claims);
    match claims.len() {
        0 => Err("no pending claims"),
        1 => {
            if binding.is_empty() {
                return Err("claim binding");
            }
            Ok((claims[0].clone(), Reduction::Direct))
        }
        _ => {
            let mut c = context(b, binding)?;
            c.append(b"polynomial-chunk", &(node.chunk as u64).to_le_bytes());
            let (claim, p) = merge::prove(&mut c, Slot(node.node.0), claims, table)?;
            Ok((claim, Reduction::Merged(p)))
        }
    }
}
pub fn verify(
    b: &Backend,
    binding: &[u8],
    node: PolynomialKey,
    claims: &[C],
    proof: &Reduction,
) -> Result<C, &'static str> {
    #[cfg(feature = "claim-diagnostics")]
    diagnostics::record(claims);
    match (claims, proof) {
        ([claim], Reduction::Direct) => {
            if binding.is_empty() {
                return Err("claim binding");
            }
            Ok(claim.clone())
        }
        (c, Reduction::Merged(p)) if c.len() > 1 => {
            let mut ctx = context(b, binding)?;
            ctx.append(b"polynomial-chunk", &(node.chunk as u64).to_le_bytes());
            merge::verify(&mut ctx, Slot(node.node.0), c, p)
        }
        _ => Err("claim reduction shape"),
    }
}
/// Collect and reduce claims in a caller-specified source order. The source
/// identity includes the DataNode and its polynomial chunk; unexpected or
/// missing sources are errors. Returned claims still require producer closure.
pub fn prove_sources(
    b: &Backend,
    binding: &[u8],
    pending: Vec<(PolynomialKey, C)>,
    sources: &[(PolynomialKey, &[Scalar])],
) -> Result<(Vec<C>, Vec<Reduction>), &'static str> {
    let mut collector = Collector::default();
    for (key, claim) in pending {
        collector.push(key, claim);
    }
    let mut claims = Vec::with_capacity(sources.len());
    let mut proofs = Vec::with_capacity(sources.len());
    for (key, table) in sources {
        let inputs = collector.take(*key)?;
        let (claim, proof) = prove(b, binding, *key, &inputs, table)?;
        claims.push(claim);
        proofs.push(proof);
    }
    if !collector.is_empty() {
        return Err("unclosed source claims");
    }
    Ok((claims, proofs))
}
/// Verify the same ordered reduction and return the claims for their producers.
pub fn verify_sources(
    b: &Backend,
    binding: &[u8],
    pending: Vec<(PolynomialKey, C)>,
    sources: &[PolynomialKey],
    proofs: &[Reduction],
) -> Result<Vec<C>, &'static str> {
    if sources.len() != proofs.len() {
        return Err("claim source count");
    }
    let mut collector = Collector::default();
    for (key, claim) in pending {
        collector.push(key, claim);
    }
    let mut claims = Vec::with_capacity(sources.len());
    for (key, proof) in sources.iter().zip(proofs) {
        let inputs = collector.take(*key)?;
        claims.push(verify(b, binding, *key, &inputs, proof)?);
    }
    if !collector.is_empty() {
        return Err("unclosed source claims");
    }
    Ok(claims)
}
#[cfg(test)]
mod tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;
    fn eval(t: &[Scalar], p: &[Scalar]) -> Scalar {
        t.iter().enumerate().fold(Scalar::new(0), |s, (i, v)| {
            s + *v
                * p.iter().enumerate().fold(Scalar::new(1), |a, (j, r)| {
                    a * if (i >> j) & 1 == 0 {
                        Scalar::new(1) - *r
                    } else {
                        *r
                    }
                })
        })
    }
    #[test]
    fn collection_and_reduction() {
        let b = crate::test_support::backend(Parameters {
            version: 1,
            num_variables: 8,
            security_bits: 32,
            pow_bits: 10,
        })
        .unwrap();
        let table: Vec<_> = (0..256).map(|x| Scalar::new(x * x + 3)).collect();
        let node = PolynomialKey {
            node: NodeId(7),
            chunk: 3,
        };
        let mut collector = Collector::default();
        let mk = |x| {
            let point = vec![Scalar::new(x); 8];
            C {
                value: eval(&table, &point),
                point,
            }
        };
        let first = mk(2);
        collector.push(node, first.clone());
        let single = collector.take(node).unwrap();
        let (v, p) = prove(&b, b"test", node, &single, &table).unwrap();
        assert_eq!(v, first);
        assert_eq!(verify(&b, b"test", node, &single, &p).unwrap(), first);
        collector.push(node, mk(2));
        collector.push(node, mk(3));
        let cs = collector.take(node).unwrap();
        assert!(collector.is_empty());
        let (v, p) = prove(&b, b"test", node, &cs, &table).unwrap();
        assert_eq!(v, verify(&b, b"test", node, &cs, &p).unwrap());
        assert_eq!(v.value, eval(&table, &v.point));
        assert!(verify(&b, b"different", node, &cs, &p).is_err());
        assert!(verify(
            &b,
            b"test",
            PolynomialKey {
                node: NodeId(7),
                chunk: 4
            },
            &cs,
            &p
        )
        .is_err());
        assert!(verify(&b, b"test", node, &cs[..1], &p).is_err());
        let pending: Vec<_> = cs.iter().cloned().map(|c| (node, c)).collect();
        let (aggregated, proofs) =
            prove_sources(&b, b"test", pending.clone(), &[(node, table.as_slice())]).unwrap();
        assert_eq!(
            aggregated,
            verify_sources(&b, b"test", pending.clone(), &[node], &proofs).unwrap()
        );
        assert!(verify_sources(&b, b"test", pending.clone(), &[], &proofs).is_err());
        assert!(prove_sources(&b, b"test", pending.clone(), &[]).is_err());
        assert!(verify_sources(&b, b"test", pending, &[node, node], &proofs).is_err());
        let mut altered = cs.clone();
        altered[1] = altered[0].clone();
        assert!(verify(&b, b"test", node, &altered, &p).is_err());
        assert!(verify(
            &b,
            b"test",
            PolynomialKey {
                node: NodeId(8),
                chunk: 3
            },
            &cs,
            &p
        )
        .is_err());
    }
}
