use super::*;

#[test]
fn the_line_names_every_counter() {
    let line = RowLaunches::default().describe();
    for name in [
        "argmax_rows",
        "status_fold",
        "pack_rows",
        "router_strided",
        "verify_greedy",
        "shortlist_rows",
    ] {
        assert!(line.contains(name), "{name} in {line}");
    }
}
