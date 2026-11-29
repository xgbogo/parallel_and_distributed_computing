use std::env;
use std::process::ExitCode;

use mf_core::{format_recommendations, initial_factors, load_instance, recommend};
use mf_threads::gradient_step_threaded;

fn thread_count() -> Result<usize, &'static str> {
    match env::var("OMP_NUM_THREADS") {
        Err(_) => Ok(1),
        Ok(value) if value.is_empty() => Ok(1),
        Ok(value) => value
            .parse::<usize>()
            .ok()
            .filter(|count| *count >= 1)
            .ok_or("mf-threads: OMP_NUM_THREADS must be a positive integer"),
    }
}

fn main() -> ExitCode {
    let mut args = env::args();
    let argv0 = args.next().unwrap_or_else(|| "mf-threads".to_string());
    let Some(path) = args.next() else {
        eprintln!("usage: {argv0} <instance.in>");
        return ExitCode::from(1);
    };
    let threads = match thread_count() {
        Ok(threads) => threads,
        Err(message) => {
            eprintln!("{message}");
            return ExitCode::from(1);
        }
    };
    let instance = match load_instance(&path) {
        Ok(instance) => instance,
        Err(err) => {
            eprintln!("readInput: {}", err.message);
            return ExitCode::from(1);
        }
    };
    let mut factors = initial_factors(instance.users, instance.items, instance.features);
    for _ in 0..instance.iterations {
        gradient_step_threaded(&instance, &mut factors, threads);
    }
    print!(
        "{}",
        format_recommendations(&recommend(&instance, &factors))
    );
    ExitCode::SUCCESS
}
