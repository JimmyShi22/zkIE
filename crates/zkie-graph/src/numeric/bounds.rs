//! Range propagation for the reviewed fixed-integer graph relations.
//! Results remain conditional on each nonlinear relation's enforced domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bound {
    pub lo: i128,
    pub hi: i128,
    pub frac: u8,
}

pub(crate) fn validate_inputs(inputs: &[Bound], same_input: bool) -> Result<(), &'static str> {
    if inputs
        .iter()
        .any(|b| b.lo > b.hi || b.lo < -(1i128 << 60) || b.hi >= (1i128 << 60) || b.frac >= 61)
    {
        return Err("input bound");
    }
    if same_input && (inputs.len() < 2 || inputs[0] != inputs[1]) {
        return Err("same input metadata");
    }
    Ok(())
}
pub(crate) fn validate_output(bound: Bound) -> Result<Bound, &'static str> {
    if bound.lo < -(1i128 << 60) || bound.hi >= (1i128 << 60) || bound.frac >= 61 {
        return Err("static wrap bound");
    }
    Ok(bound)
}
pub fn infer(version: &[u8], inputs: &[Bound], same_input: bool) -> Result<Bound, &'static str> {
    validate_inputs(inputs, same_input)?;
    let a = *inputs.first().ok_or("input metadata")?;
    let other = || inputs.get(1).copied().ok_or("input metadata");
    let bound = match version {
        b"add-v1" => return crate::node::op_node::add::infer_bounds(inputs, same_input),
        b"mul-cubic-v1" => return crate::node::op_node::multiply::infer_bounds(inputs, same_input),
        b"division-rne-bounded-research-v1" => {
            let c = other()?;
            // The relation verifies its positive denominator and signed quotient ranges.
            let dl = c.lo.max(1);
            let dh = c.hi.min(1 << 20);
            if dl > dh {
                return Err("division domain");
            }
            let candidates = [
                a.lo.div_euclid(dl),
                a.lo.div_euclid(dh),
                a.hi.div_euclid(dl),
                a.hi.div_euclid(dh),
            ];
            let lo = (*candidates.iter().min().unwrap() - 1).max(-(1 << 15));
            let hi = (*candidates.iter().max().unwrap() + 1).min((1 << 15) - 1);
            if lo > hi {
                return Err("division quotient domain");
            }
            Bound {
                lo,
                hi,
                frac: a.frac.checked_sub(c.frac).ok_or("division precision")?,
            }
        }
        b"isqrt-bounded-research-v1" => {
            if a.frac % 2 != 0 {
                return Err("sqrt precision");
            }
            let lo = a.lo.max(0);
            let hi = a.hi.min((1i128 << 40) - 1);
            if lo > hi {
                return Err("sqrt domain");
            }
            let root = |x: i128| {
                let (mut l, mut h) = (0i128, 1i128 << 20);
                while l + 1 < h {
                    let m = (l + h) / 2;
                    if m * m <= x {
                        l = m
                    } else {
                        h = m
                    }
                }
                l
            };
            Bound {
                lo: root(lo),
                hi: root(hi),
                frac: a.frac / 2,
            }
        }
        b"exp-q8-research-v1" | b"exp-q8-linked-v1" => {
            if a.frac != 8 {
                return Err("exp precision");
            }
            Bound {
                lo: 0,
                hi: 65536,
                frac: 16,
            }
        }
        b"gelu-q8-research-v1" | b"gelu-q8-linked-v1" => {
            if a.frac != 8 {
                return Err("gelu precision");
            }
            Bound {
                lo: -(1 << 30),
                hi: 1 << 30,
                frac: 8,
            }
        }
        _ => return Err("numeric relation metadata"),
    };
    validate_output(bound)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_invalid_or_overflowing_input_bounds() {
        let invalid = Bound {
            lo: i128::MIN,
            hi: i128::MAX,
            frac: 0,
        };
        assert!(infer(b"mul-cubic-v1", &[invalid, invalid], true).is_err());
        let a = Bound {
            lo: 0,
            hi: 4,
            frac: 0,
        };
        let b = Bound {
            lo: 0,
            hi: 5,
            frac: 0,
        };
        assert!(infer(b"mul-cubic-v1", &[a, b], true).is_err());
        assert_eq!(
            infer(b"mul-cubic-v1", &[a, a], true).unwrap(),
            Bound {
                lo: 0,
                hi: 16,
                frac: 0
            }
        );
    }
}
