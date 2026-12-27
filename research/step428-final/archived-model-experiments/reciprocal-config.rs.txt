//! Experimental reciprocal-LayerNorm candidate; not the default model path.
use zkie_graph::node::op_node::layer_norm::{
    reciprocal_instance, PortBudget, PortPrecision, PortPrecisions,
};
pub fn candidate() -> reciprocal_instance::Config {
    candidate_with_fraction(19).expect("supported reciprocal precision")
}
/// Configure the row-shared reciprocal without altering the Q19 baseline.
pub fn candidate_with_fraction(
    fraction_bits: u8,
) -> Result<reciprocal_instance::Config, &'static str> {
    if !(12..=19).contains(&fraction_bits) {
        return Err("unsupported reciprocal precision");
    }
    let reciprocal_max = (100_000u128 << (2 * u32::from(fraction_bits))).isqrt();
    let reciprocal_max =
        i64::try_from(reciprocal_max).map_err(|_| "reciprocal precision overflow")?;
    let budget = PortBudget {
        reference: "experimental",
        metric: "absolute",
        aggregation: "element",
        domain: "bounded inputs",
        numerator: 1,
        denominator: 1,
        worst_case: false,
    };
    let port = |fraction_bits, total_bits, min, max| PortPrecision {
        fraction_bits,
        total_bits,
        min,
        max,
        zero_point: 0,
        budget,
    };
    let x = port(51, 58, -(1i64 << 57), (1i64 << 57) - 1);
    let affine = port(12, 14, -(1i64 << 13), (1i64 << 13) - 1);
    let output = port(12, 21, -(1i64 << 20), (1i64 << 20) - 1);
    let c = reciprocal_instance::Config {
        features: 768,
        ports: PortPrecisions {
            x,
            a: x,
            b: port(fraction_bits, 29, 1, reciprocal_max),
            gamma: affine,
            beta: affine,
            y: output,
        },
        normalized_fraction_bits: 12,
        normalized_total_bits: 18,
        limb_bits: 20,
        epsilon_numerator: 1,
        epsilon_denominator: 100000,
    };
    reciprocal_instance::Frozen::new(c)?;
    Ok(c)
}
/// The same tensor operator instantiated for the original Q12 input.
pub fn ln1_candidate() -> reciprocal_instance::Config {
    let mut c = candidate();
    let x = PortPrecision {
        fraction_bits: 12,
        total_bits: 16,
        min: -(1i64 << 15),
        max: (1i64 << 15) - 1,
        ..c.ports.x
    };
    c.ports.x = x;
    c.ports.a = x;
    c.ports.b = PortPrecision {
        fraction_bits: 12,
        total_bits: 29,
        min: 1,
        max: 1295268,
        ..c.ports.b
    };
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn split_remainder_range_is_implied_by_bounded_middle_fragments() {
        use zkie_graph::node::op_node::layer_norm::{
            reciprocal_tensor_plan,
            reciprocal_tensor_sources::{specification, Layout, Source},
        };
        for bits in [12, 19] {
            let instance =
                reciprocal_instance::Frozen::new(candidate_with_fraction(bits).unwrap()).unwrap();
            let plan = reciprocal_tensor_plan::build(&instance, 4, 8).unwrap();
            for k in 0..3 {
                let middle = [0, 1].map(|j| {
                    specification(&plan, &instance, Source::Middle(j, k))
                        .unwrap()
                        .range
                        .unwrap()
                });
                let layout = Layout::new(&plan).unwrap();
                assert!(!layout.all_sources().contains(&Source::Remainder(1, k)));
                for mapping in [&layout.statistics, &layout.mean, &layout.product] {
                    assert!(mapping.values().any(|v| *v == Source::Middle(0, k)));
                    assert!(mapping.values().any(|v| *v == Source::Middle(1, k)));
                }
                let lo = middle[0].1;
                let hi = middle[1].1;
                assert_eq!(lo + hi, instance.config().limb_bits);
                let maximum = ((1u64 << lo) - 1) + (((1u64 << hi) - 1) << lo);
                assert_eq!(maximum, (1u64 << instance.config().limb_bits) - 1);
                assert!(specification(&plan, &instance, Source::Remainder(0, k))
                    .unwrap()
                    .range
                    .is_some());
            }
        }
        let direct = reciprocal_instance::Frozen::new(ln1_candidate()).unwrap();
        let plan = reciprocal_tensor_plan::build(&direct, 4, 8).unwrap();
        assert!(specification(&plan, &direct, Source::Remainder(0, 0))
            .unwrap()
            .range
            .is_none());
    }

    #[test]
    fn statistics_use_native_row_claims_only_without_pcs_padding() {
        use zkie_graph::node::op_node::layer_norm::{
            reciprocal_tensor_plan,
            reciprocal_tensor_sources::{Layout, Source},
        };
        let instance =
            reciprocal_instance::Frozen::new(candidate_with_fraction(12).unwrap()).unwrap();
        for (bits, expected) in [(4, false), (6, true), (9, true)] {
            let plan = reciprocal_tensor_plan::build(&instance, bits, 8).unwrap();
            assert_eq!(plan.statistics.virtualized, expected);
            let layout = Layout::new(&plan).unwrap();
            assert_eq!(
                layout
                    .statistics
                    .values()
                    .any(|s| matches!(s, Source::Statistic(_))),
                !expected
            );
            assert!(layout
                .row
                .values()
                .any(|s| matches!(s, Source::Statistic(_))));
        }
    }

    #[test]
    fn reciprocal_fraction_is_frozen_and_checked() {
        let q12 = candidate_with_fraction(12).unwrap();
        let q19 = candidate_with_fraction(19).unwrap();
        let a = reciprocal_instance::Frozen::new(q12).unwrap();
        let b = reciprocal_instance::Frozen::new(q19).unwrap();
        assert_eq!((q12.ports.b.max, q19.ports.b.max), (1_295_268, 165_794_422));
        assert_eq!(
            (
                a.profile().unwrap().product_shift,
                b.profile().unwrap().product_shift
            ),
            (51, 58)
        );
        assert_ne!(a.canonical_spec(), b.canonical_spec());
        assert_eq!(
            b.canonical_spec(),
            reciprocal_instance::Frozen::new(candidate())
                .unwrap()
                .canonical_spec()
        );
        assert!(candidate_with_fraction(11).is_err());
        assert!(candidate_with_fraction(20).is_err());
    }
}
