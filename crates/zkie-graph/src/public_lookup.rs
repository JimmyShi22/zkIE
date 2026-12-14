//! Exact, transparent membership checking against a verifier-owned public table.
//!
//! This is not a cryptographic lookup argument: the verifier must independently
//! know the entire table and each integer input. It does not authenticate their
//! origins, select table versions, convert integers to fields, or define routing.

/// A table the caller has already authenticated and selected. Rows are exact
/// signed integer pairs; duplicate rows and multiple outputs per input are
/// allowed because this checks set membership, not function uniqueness.
pub struct TrustedPublicLookup<'a> {
    rows: &'a [(i64, i64)],
}

#[derive(Debug, PartialEq, Eq)]
pub enum LookupError {
    EmptyTable,
    EmptyInputs,
    LengthMismatch,
    NotMember { index: usize },
}

impl<'a> TrustedPublicLookup<'a> {
    /// Passing a table here does not establish that it is trusted; the
    /// verifier is responsible for selecting and authenticating it externally.
    pub fn new(rows: &'a [(i64, i64)]) -> Result<Self, LookupError> {
        if rows.is_empty() { return Err(LookupError::EmptyTable); }
        Ok(Self { rows })
    }

    /// Check every verifier-owned input against the corresponding claimed
    /// output. Exact length is mandatory; an empty batch is rejected so it
    /// cannot be confused with verification of an intended nonempty relation.
    /// For each input at least one identical `(input, output)` row must exist.
    /// This does not verify where the inputs came from or bind them to a proof.
    pub fn verify(&self, expected_inputs: &[i64], claimed_outputs: &[i64]) -> Result<(), LookupError> {
        if expected_inputs.is_empty() { return Err(LookupError::EmptyInputs); }
        if expected_inputs.len() != claimed_outputs.len() { return Err(LookupError::LengthMismatch); }
        for (index, (&input, &output)) in expected_inputs.iter().zip(claimed_outputs).enumerate() {
            if !self.rows.contains(&(input, output)) { return Err(LookupError::NotMember { index }); }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checks_every_exact_pair_and_rejects_shape_errors() {
        let rows=[(i64::MIN,7),(-2,4),(0,0),(2,4),(i64::MAX,9)];
        let table=TrustedPublicLookup::new(&rows).unwrap();
        assert_eq!(table.verify(&[i64::MIN,-2,2,i64::MAX],&[7,4,4,9]),Ok(()));
        assert_eq!(table.verify(&[-2,2],&[4,5]),Err(LookupError::NotMember{index:1}));
        assert_eq!(table.verify(&[-1],&[4]),Err(LookupError::NotMember{index:0}));
        assert_eq!(table.verify(&[2],&[]),Err(LookupError::LengthMismatch));
        assert_eq!(table.verify(&[2],&[4,4]),Err(LookupError::LengthMismatch));
        assert_eq!(table.verify(&[],&[]),Err(LookupError::EmptyInputs));
        assert!(matches!(TrustedPublicLookup::new(&[]),Err(LookupError::EmptyTable)));
    }
    #[test]
    fn duplicate_and_nonfunctional_rows_have_explicit_set_semantics() {
        let table=TrustedPublicLookup::new(&[(1,2),(1,2),(1,3)]).unwrap();
        assert_eq!(table.verify(&[1,1],&[2,3]),Ok(()));
        assert_eq!(table.verify(&[1],&[4]),Err(LookupError::NotMember{index:0}));
    }
    #[test]
    fn checked_public_addition_can_feed_exact_lookup_without_rounding() {
        let a=[-2_i64,0,2]; let b=[1_i64,0,1];
        let inputs: Vec<_>=a.iter().zip(b).map(|(a,b)|a.checked_add(b).unwrap()).collect();
        let table=TrustedPublicLookup::new(&[(-1,1),(0,0),(3,9)]).unwrap();
        assert_eq!(table.verify(&inputs,&[1,0,9]),Ok(()));
        assert_eq!(table.verify(&inputs,&[1,0,8]),Err(LookupError::NotMember{index:2}));
        assert_eq!(i64::MAX.checked_add(1),None);
    }
}
