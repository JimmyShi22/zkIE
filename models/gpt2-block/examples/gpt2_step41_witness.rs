fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let seed = args.first().map(|s| s.parse().unwrap()).unwrap_or(7);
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
    for r in trace.rounds {
        println!(
            "round {} {} {} {} {} {}",
            r.operation, r.numerator, r.denominator, r.truncated, r.remainder, r.rounded
        );
    }
    for r in trace.square_roots {
        println!("sqrt {} {} {}", r.operation, r.radicand, r.root);
    }
    for r in trace.attention_rows {
        print!(
            "row {} {} {} {}",
            r.head,
            r.token,
            r.maximum,
            r.scores.len()
        );
        for value in r.scores.iter().chain(&r.terms).chain(&r.probabilities) {
            print!(" {value}");
        }
        println!();
    }
}
