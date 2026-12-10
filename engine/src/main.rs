use std::process::ExitCode;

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
                Err(error) => {
                    eprintln!("fifisrv: {error}");
                    return ExitCode::FAILURE;
                }
            }
        }
        Err(error) => {
            eprintln!("fifisrv: {error}");
            return ExitCode::FAILURE;
        }
        Ok(None) => {}
    }
    match fifi::server::run_cli(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("fifisrv: {error}");
            ExitCode::FAILURE
        }
    }
}
