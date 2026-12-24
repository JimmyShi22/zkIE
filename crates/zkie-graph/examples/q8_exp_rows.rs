use zkie_graph::node::op_node::exponential::relation::{prepare, static_table};
fn main() {
    let table = static_table();
    let mut values = Vec::new();
    let flush = |values: &mut Vec<i64>| {
        let len = values.len();
        if len == 0 {
            return;
        }
        values.resize(256, 0);
        let w = prepare(values, &table).expect("valid rows");
        for i in 0..len {
            println!("{} {}", values[i], w.output[i]);
        }
        values.clear();
    };
    for z in -4096..=0 {
        values.push(z);
        if values.len() == 256 {
            flush(&mut values);
        }
    }
    for z in [-(1i64 << 31) + 1, -2147480000] {
        values.push(z);
    }
    flush(&mut values);
}
