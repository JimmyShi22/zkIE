//! Canonical identities for verifier-owned static data and fixed graph catalogues.
//! The caller must independently validate all graph and commitment semantics.
use super::buckets::BucketSet;
use sha2::{Digest, Sha256};
use zkie_graph::numeric::contract::ProofDagId;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StaticRecord {
    pub name: String,
    pub encoding: Vec<u8>,
    pub pcs_parameters: Vec<u8>,
    pub commitment: Vec<u8>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StaticSetId(pub [u8; 32]);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelCommitment(pub [u8; 32]);
fn frame(bytes: &mut Vec<u8>, value: &[u8]) -> Result<(), &'static str> {
    let len = u64::try_from(value.len()).map_err(|_| "identity length")?;
    bytes.extend_from_slice(&len.to_le_bytes());
    bytes.extend_from_slice(value);
    Ok(())
}
impl StaticSetId {
    pub fn from_records(records: &[StaticRecord]) -> Result<Self, &'static str> {
        if records.is_empty() {
            return Err("empty static set");
        }
        let mut sorted: Vec<_> = records.iter().collect();
        sorted.sort_by(|a, b| a.name.cmp(&b.name));
        if sorted.iter().any(|r| {
            r.name.is_empty()
                || r.encoding.is_empty()
                || r.pcs_parameters.is_empty()
                || r.commitment.is_empty()
        }) || sorted.windows(2).any(|p| p[0].name == p[1].name)
        {
            return Err("invalid static set");
        }
        let mut bytes = b"zkie-static-set-v1".to_vec();
        bytes.extend_from_slice(
            &u64::try_from(sorted.len())
                .map_err(|_| "identity length")?
                .to_le_bytes(),
        );
        for r in sorted {
            for field in [
                r.name.as_bytes(),
                &r.encoding,
                &r.pcs_parameters,
                &r.commitment,
            ] {
                frame(&mut bytes, field)?;
            }
        }
        Ok(Self(Sha256::digest(bytes).into()))
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PublishedGraphs {
    buckets: BucketSet,
    entries: Box<[(usize, ProofDagId)]>,
    identity: ModelCommitment,
}
impl PublishedGraphs {
    /// Entries must already be compiled and verifier-approved in exactly bucket order.
    pub fn new(
        model_version: &[u8],
        static_id: StaticSetId,
        buckets: BucketSet,
        entries: &[(usize, ProofDagId)],
        rules: &[u8],
    ) -> Result<Self, &'static str> {
        if model_version.is_empty()
            || rules.is_empty()
            || entries.len() != buckets.capacities().len()
            || entries
                .iter()
                .zip(buckets.capacities())
                .any(|((t, _), expected)| t != expected)
        {
            return Err("invalid publication manifest");
        }
        let mut bytes = b"zkie-model-publication-v1".to_vec();
        frame(&mut bytes, model_version)?;
        bytes.extend_from_slice(&static_id.0);
        frame(&mut bytes, rules)?;
        bytes.extend_from_slice(
            &u64::try_from(entries.len())
                .map_err(|_| "identity length")?
                .to_le_bytes(),
        );
        for (capacity, dag) in entries {
            bytes.extend_from_slice(
                &u64::try_from(*capacity)
                    .map_err(|_| "identity length")?
                    .to_le_bytes(),
            );
            bytes.extend_from_slice(&dag.0);
        }
        Ok(Self {
            buckets,
            entries: entries.into(),
            identity: ModelCommitment(Sha256::digest(bytes).into()),
        })
    }
    pub fn identity(&self) -> ModelCommitment {
        self.identity
    }
    pub fn select(&self, length: usize) -> Result<(usize, ProofDagId), &'static str> {
        let capacity = self.buckets.select(length)?;
        let (_, dag) = self
            .entries
            .iter()
            .find(|(t, _)| *t == capacity)
            .ok_or("missing approved graph")?;
        Ok((capacity, *dag))
    }
    pub fn check_request(
        &self,
        length: usize,
        claimed_capacity: usize,
        claimed_dag: ProofDagId,
    ) -> Result<(), &'static str> {
        if self.select(length)? != (claimed_capacity, claimed_dag) {
            return Err("request graph mismatch");
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn record(name: &str, v: u8) -> StaticRecord {
        StaticRecord {
            name: name.into(),
            encoding: vec![1],
            pcs_parameters: vec![2],
            commitment: vec![v],
        }
    }
    #[test]
    fn static_set_is_order_independent_but_binds_each_field() {
        let a = record("weight", 3);
        let b = record("table", 4);
        let id = StaticSetId::from_records(&[a.clone(), b.clone()]).unwrap();
        assert_eq!(
            id,
            StaticSetId::from_records(&[b.clone(), a.clone()]).unwrap()
        );
        let mut changed = a.clone();
        changed.commitment.push(1);
        assert_ne!(id, StaticSetId::from_records(&[changed, b]).unwrap());
        assert!(StaticSetId::from_records(&[a.clone(), a]).is_err());
    }
    #[test]
    fn publication_binds_every_bucket_static_and_rules_and_rejects_wrong_request() {
        let set = BucketSet::new(&[16, 64, 512], 1024).unwrap();
        let entries = [
            (16, ProofDagId([1; 32])),
            (64, ProofDagId([2; 32])),
            (512, ProofDagId([3; 32])),
        ];
        let mk = |id, rules: &[u8]| {
            PublishedGraphs::new(
                b"model",
                StaticSetId([id; 32]),
                set.clone(),
                &entries,
                rules,
            )
            .unwrap()
        };
        let p = mk(4, b"rule");
        assert_ne!(p.identity(), mk(5, b"rule").identity());
        assert_ne!(p.identity(), mk(4, b"other").identity());
        for l in 1..=512 {
            let (t, d) = p.select(l).unwrap();
            assert!(p.check_request(l, t, d).is_ok());
            assert!(p.check_request(l, t, ProofDagId([0; 32])).is_err());
        }
        assert!(p.check_request(60, 512, entries[2].1).is_err());
        assert!(p.select(0).is_err());
        assert!(
            PublishedGraphs::new(b"model", StaticSetId([0; 32]), set, &entries[..2], b"rule")
                .is_err()
        );
    }
}
/// An identity for a model definition, independent of execution capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelDefinitionId(pub [u8; 32]);

/// Verifier-approved identity of one fixed graph and its static commitments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BucketCommitment(pub [u8; 32]);

impl BucketCommitment {
    /// The caller must validate that these records describe the intended model.
    pub fn derive(
        model: ModelDefinitionId,
        capacity: usize,
        dag: ProofDagId,
        static_id: StaticSetId,
    ) -> Result<Self, &'static str> {
        let capacity = u64::try_from(capacity).map_err(|_| "bucket identity length")?;
        if capacity == 0 || !capacity.is_power_of_two() {
            return Err("invalid bucket identity");
        }
        let mut h = Sha256::new();
        h.update(b"zkie-bucket-execution-v1");
        h.update(model.0);
        h.update(capacity.to_le_bytes());
        h.update(dag.0);
        h.update(static_id.0);
        Ok(Self(h.finalize().into()))
    }
}

/// Externally approved bucket commitments. Entries may be loaded independently.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApprovedBuckets {
    buckets: BucketSet,
    entries: Box<[(usize, BucketCommitment)]>,
}
impl ApprovedBuckets {
    pub fn new(
        buckets: BucketSet,
        entries: &[(usize, BucketCommitment)],
    ) -> Result<Self, &'static str> {
        if entries.windows(2).any(|p| p[0].0 >= p[1].0)
            || entries
                .iter()
                .any(|(t, _)| !buckets.capacities().contains(t))
        {
            return Err("invalid approved bucket registry");
        }
        Ok(Self {
            buckets,
            entries: entries.into(),
        })
    }
    pub fn select(&self, length: usize) -> Result<(usize, BucketCommitment), &'static str> {
        let bucket = self.buckets.select(length)?;
        let (_, commitment) = self
            .entries
            .iter()
            .find(|(t, _)| *t == bucket)
            .ok_or("missing approved bucket commitment")?;
        Ok((bucket, *commitment))
    }
    pub fn check_request(
        &self,
        length: usize,
        bucket: usize,
        commitment: BucketCommitment,
    ) -> Result<(), &'static str> {
        if self.select(length)? != (bucket, commitment) {
            return Err("request bucket commitment mismatch");
        }
        Ok(())
    }
}

#[cfg(test)]
mod independent_bucket_tests {
    use super::*;
    #[test]
    fn approved_selection_is_independent_and_canonical() {
        let set = BucketSet::new(&[16, 64, 512], 512).unwrap();
        let id = ModelDefinitionId([1; 32]);
        let a =
            BucketCommitment::derive(id, 16, ProofDagId([2; 32]), StaticSetId([3; 32])).unwrap();
        let b =
            BucketCommitment::derive(id, 64, ProofDagId([4; 32]), StaticSetId([3; 32])).unwrap();
        let registry = ApprovedBuckets::new(set.clone(), &[(16, a), (64, b)]).unwrap();
        assert_eq!(registry.select(1), Ok((16, a)));
        assert_eq!(registry.select(60), Ok((64, b)));
        assert!(registry.select(65).is_err());
        assert!(registry.check_request(60, 16, a).is_err());
        assert!(registry.check_request(60, 64, a).is_err());
        assert!(registry.select(0).is_err());
        assert!(ApprovedBuckets::new(set, &[(64, b), (16, a)]).is_err());
        assert_ne!(
            a,
            BucketCommitment::derive(
                ModelDefinitionId([9; 32]),
                16,
                ProofDagId([2; 32]),
                StaticSetId([3; 32])
            )
            .unwrap()
        );
        assert_ne!(
            a,
            BucketCommitment::derive(id, 16, ProofDagId([8; 32]), StaticSetId([3; 32])).unwrap()
        );
        assert_ne!(
            a,
            BucketCommitment::derive(id, 16, ProofDagId([2; 32]), StaticSetId([7; 32])).unwrap()
        );
    }
}
