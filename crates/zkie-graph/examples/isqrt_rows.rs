use zkie_graph::node::op_node::integer_sqrt::{compute, ROOT_COLUMN};
fn main() {
    let mut values = Vec::new();
    let flush = |values: &mut Vec<i64>| {
        let len = values.len();
        if len == 0 {
            return;
        }
        values.resize(256, 0);
        let w = compute(values).expect("valid rows");
        for i in 0..len {
            println!("{} {}", values[i], w.columns[ROOT_COLUMN][i]);
        }
        values.clear();
    };
    for root in (0i64..=65535).step_by(17) {
        let square = root * root;
        for n in [square - 1, square, square + 2 * root] {
            if n >= 0 {
                values.push(n);
                if values.len() == 256 {
                    flush(&mut values);
                }
            }
        }
    }
    values.push((1i64 << 40) - 1);
    flush(&mut values);
}
