//! Allocation-free diagnostics for the four explicitly requested configurations.
use zkie_core::pcs::whir::{Backend, Parameters};
fn main() {
    for (cap, budget) in [(27, 25), (28, 26), (29, 27), (30, 28)] {
        for variables in 5..=cap {
            let p = Parameters {
                version: 1,
                num_variables: variables,
                security_bits: 90,
                pow_bits: budget,
            };
            match Backend::parameter_capacity(p) {
                Ok(c) => println!("cap={cap} budget={budget} variables={variables} fft={} required_pow={} raw_bytes={} fields={:?} status=ok", c.fft_variables,c.required_pow_bits,c.raw_field_bytes, Backend::parameter_pow_fields(p).unwrap()),
                Err(e) => println!("cap={cap} budget={budget} variables={variables} status=rejected error={e:?}"),
            }
        }
    }
}
