use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // `--check-config` runs preflight validation without touching devices or binding a port.
    match inference_engine::server::parse_check_config_args(&args) {
        Ok(Some(path)) => {
            match inference_engine::server::preflight_config(&path, |name| std::env::var(name).ok())
            {
                Ok(summary) => {
                    println!("{}", summary.format_summary());
                    return ExitCode::SUCCESS;
                }
                Err(error) => {
                    eprintln!("enginesrv: {error}");
                    return ExitCode::FAILURE;
                }
            }
        }
        Err(error) => {
            eprintln!("enginesrv: {error}");
            return ExitCode::FAILURE;
        }
        Ok(None) => {}
    }
    match inference_engine::server::run_cli(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("enginesrv: {error}");
            ExitCode::FAILURE
        }
    }
}
