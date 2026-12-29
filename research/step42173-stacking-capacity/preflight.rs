use zkie_core::pcs::whir::{Backend, Parameters};
fn main() {
    for variables in 5..=40 {
        let p = Parameters {
            version: 1,
            num_variables: variables,
            security_bits: 90,
            pow_bits: 17,
        };
        match Backend::parameter_capacity(p) {
            Ok(c) => println!(
                "variables={} fft_variables={} required_pow={} raw_bytes={} status=ok",
                c.variables, c.fft_variables, c.required_pow_bits, c.raw_field_bytes
            ),
            Err(e) => println!("variables={variables} status=rejected error={e:?}"),
        }
    }
}
