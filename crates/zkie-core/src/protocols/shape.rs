//! Checked multilinear table shapes for reusable protocol components.
//! The current bound limits allocations; it is not a PCS security parameter.
/// Allocation guard for the score tensor up to 1,024 tokens (16 × 1,024 × 1,024).
/// This is an engineering capacity limit, not a field or security parameter.
pub const MAX_VARIABLES: usize = 24;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    variables: usize,
    lanes: usize,
}
impl Shape {
    pub fn new(variables: usize) -> Result<Self, &'static str> {
        if !(1..=MAX_VARIABLES).contains(&variables) {
            return Err("shape");
        }
        Ok(Self {
            variables,
            lanes: 1usize << variables,
        })
    }
    pub fn from_lanes(lanes: usize) -> Result<Self, &'static str> {
        if !lanes.is_power_of_two() {
            return Err("shape");
        }
        let shape = Self::new(lanes.trailing_zeros() as usize)?;
        if shape.lanes != lanes {
            return Err("shape");
        }
        Ok(shape)
    }
    pub fn variables(self) -> usize {
        self.variables
    }
    pub fn lanes(self) -> usize {
        self.lanes
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validates_shape_without_overflow() {
        assert_eq!(Shape::from_lanes(512).unwrap(), Shape::new(9).unwrap());
        for n in [0, 1, 3, usize::MAX] {
            assert!(Shape::from_lanes(n).is_err());
        }
        assert_eq!(Shape::new(22).unwrap().lanes(), 1 << 22);
        assert_eq!(Shape::new(24).unwrap().lanes(), 1 << 24);
        assert!(Shape::new(25).is_err());
    }
}
