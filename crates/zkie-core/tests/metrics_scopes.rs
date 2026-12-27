#[test]
fn scoped_counts_are_exclusive_and_sum_to_global() {
    use zkie_core::metrics::{self, Event, Guard, Scope};
    metrics::enable(true);
    metrics::reset();
    {
        let _a = Scope::new("outer");
        let _commit = Guard::new(Event::Commit);
        {
            let _b = Scope::new("inner");
            let _open = Guard::new(Event::Open);
        }
    }
    let global = metrics::snapshot();
    let scoped = metrics::scoped_snapshot();
    for event in ["pcs_commit", "pcs_open"] {
        let expected = global.iter().find(|x| x.0 == event).unwrap().1;
        let actual: u64 = scoped.iter().filter(|x| x.1 == event).map(|x| x.2).sum();
        assert_eq!(expected, actual);
    }
    assert!(scoped
        .iter()
        .any(|x| x.0 == "outer" && x.1 == "pcs_commit" && x.2 == 1));
    assert!(scoped
        .iter()
        .any(|x| x.0 == "outer/inner" && x.1 == "pcs_open" && x.2 == 1));
    metrics::enable(false);
    metrics::reset();
}
