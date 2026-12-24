use zkie_graph::node::op_node::rounded_division::compute;
fn main() {
    let mut nums = Vec::new();
    let mut dens = Vec::new();
    let flush = |nums: &mut Vec<i64>, dens: &mut Vec<i64>| {
        let len = nums.len();
        if len == 0 {
            return;
        }
        nums.resize(256, 0);
        dens.resize(256, 1);
        let w = compute(nums, dens).expect("valid rows");
        for i in 0..len {
            println!("{} {} {}", nums[i], dens[i], w.columns[2][i]);
        }
        nums.clear();
        dens.clear();
    };
    for d in 1..=32 {
        for n in -512..=512 {
            nums.push(n);
            dens.push(d);
            if nums.len() == 256 {
                flush(&mut nums, &mut dens);
            }
        }
    }
    flush(&mut nums, &mut dens);
}
