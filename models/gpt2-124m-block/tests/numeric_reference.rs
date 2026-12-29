#[path = "common/reference.rs"]
mod reference;
use reference::compute_row;
use serde_json::Value;
use zkie_gpt2_124m_block::Config;
fn vec(v: &Value) -> Vec<i128> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap() as i128)
        .collect()
}
#[test]
fn native_capture_matches_independent_integer_reference() {
    for fixture in [
        include_str!("fixtures/calibration.json"),
        include_str!("fixtures/validation.json"),
    ] {
        let data: Value = serde_json::from_str(fixture).unwrap();
        for case in data["cases"].as_array().unwrap() {
            let bits = case["bits"].as_u64().unwrap() as u32;
            for row in case["rows"].as_array().unwrap() {
                let c = Config {
                    range_strategy: zkie_core::protocols::range::strategy::Strategy::Bits,
                    requantization: zkie_core::protocols::division::constant_floor::Rounding::Floor,
                    fx: bits,
                    input_bits: (bits + 4) as u8,
                    sqrt_bits: 40,
                    fg: bits,
                    fb: bits,
                    fy: bits,
                    k: bits,
                    epsilon: row["E"].as_u64().unwrap() as u128,
                    target: row["T"].as_u64().unwrap() as u128,
                    l_min: 64,
                };
                let v =
                    compute_row(&vec(&row["X"]), &vec(&row["G"]), &vec(&row["beta"]), c).unwrap();
                assert_eq!(v.a, row["A"].as_i64().unwrap() as i128);
                for (actual, name) in [
                    (v.ra, "RA"),
                    (v.q, "Q"),
                    (v.r, "R"),
                    (v.d, "D"),
                    (v.l, "L"),
                    (v.b, "B"),
                    (v.u, "U"),
                ] {
                    assert_eq!(actual, row[name].as_u64().unwrap() as u128, "{}", name);
                }
                assert_eq!(v.z, vec(&row["Z"]));
                assert_eq!(v.y, vec(&row["Y"]));
            }
        }
    }
}
