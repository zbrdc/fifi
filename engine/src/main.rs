use std::process::ExitCode;

/// The failure line every exit shares. Only a terminal ever gets a cat, and the
/// cause stays the last line: a worker's stderr tail is quoted as the cause.
fn fail(error: impl std::fmt::Display) -> ExitCode {
    if let Some(cat) = fifi::cats::failure(std::io::IsTerminal::is_terminal(&std::io::stderr())) {
        eprintln!("{cat}");
    }
    eprintln!("fifisrv: {error}");
    ExitCode::FAILURE
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // `--check-config` runs preflight validation without touching devices or binding a port.
    match fifi::server::parse_check_config_args(&args) {
        Ok(Some(path)) => {
            match fifi::server::preflight_config(&path, |name| std::env::var(name).ok()) {
                Ok(summary) => {
                    println!("{}", summary.format_summary());
                    return ExitCode::SUCCESS;
                }
                Err(error) => return fail(error),
            }
        }
        Err(error) => return fail(error),
        Ok(None) => {}
    }
    match fifi::server::run_cli(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => fail(error),
    }
}
