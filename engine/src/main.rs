use std::process::ExitCode;

/// The failure line every exit shares; now and then a cat keeps it company.
fn fail(error: impl std::fmt::Display) -> ExitCode {
    eprintln!("fifisrv: {error}");
    if let Some(cat) = fifi::cats::rare() {
        eprintln!("{cat}");
    }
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
