//! Compile-time capacity catalogue and canonical request selection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BucketSet {
    capacities: Box<[usize]>,
}
impl BucketSet {
    /// The caller supplies the one model-owned, ordered build configuration.
    pub fn new(capacities: &[usize], maximum: usize) -> Result<Self, &'static str> {
        if capacities.is_empty()
            || capacities
                .iter()
                .any(|&t| t == 0 || !t.is_power_of_two() || t > maximum)
            || capacities.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err("invalid compiled tensor buckets");
        }
        Ok(Self {
            capacities: capacities.into(),
        })
    }
    pub fn capacities(&self) -> &[usize] {
        &self.capacities
    }
    pub fn select(&self, length: usize) -> Result<usize, &'static str> {
        if length == 0 {
            return Err("empty input length");
        }
        self.capacities
            .iter()
            .copied()
            .find(|&t| t >= length)
            .ok_or("input exceeds compiled buckets")
    }
    pub fn check_choice(&self, length: usize, chosen: usize) -> Result<(), &'static str> {
        if self.select(length)? != chosen {
            return Err("noncanonical tensor bucket");
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::BucketSet;
    #[test]
    fn every_length_selects_the_minimal_enabled_bucket() {
        let set = BucketSet::new(&[16, 64, 512], 1024).unwrap();
        for l in 1..=512 {
            let expected = if l <= 16 {
                16
            } else if l <= 64 {
                64
            } else {
                512
            };
            assert_eq!(set.select(l), Ok(expected));
            assert!(set.check_choice(l, expected).is_ok());
            for &other in set.capacities() {
                if other != expected {
                    assert!(set.check_choice(l, other).is_err());
                }
            }
        }
        for l in [0, 513, 1024, usize::MAX] {
            assert!(set.select(l).is_err());
        }
    }
    #[test]
    fn rejects_malformed_build_configurations() {
        for x in [
            &[][..],
            &[0][..],
            &[16, 16][..],
            &[64, 16][..],
            &[12, 64][..],
            &[16, 2048][..],
        ] {
            assert!(BucketSet::new(x, 1024).is_err());
        }
    }
}
