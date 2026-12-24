fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let seed = args.first().map(|s| s.parse().unwrap()).unwrap_or(7);
    let start = std::time::Instant::now();
    let trace = if args.len() == 13 {
        let values: Vec<i128> = args[1..].iter().map(|x| x.parse().unwrap()).collect();
        let input: Vec<Vec<i128>> = values.chunks(4).map(|r| r.to_vec()).collect();
        zkie_gpt2_block::numeric::run_with_input(seed, &input)
    } else if args.len() <= 1 {
        zkie_gpt2_block::numeric::run(seed)
    } else {
        Err("expected seed and 12 integer components")
    }
    .expect("integer forward");
    let total = start.elapsed().as_nanos();
    for (name, matrix) in trace.stages {
        print!("{name}");
        for row in matrix {
            for value in row {
                print!(" {value}");
            }
        }
        println!();
    }
    for (name, ns) in trace.nanos {
        eprintln!("node {name} {ns} ns");
    }
    eprintln!("inference {total} ns");
}
