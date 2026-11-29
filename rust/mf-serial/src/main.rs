use std::env;
use std::process::ExitCode;

use mf_core::{format_recommendations, gradient_step, initial_factors, load_instance, recommend};

fn main() -> ExitCode {
    let mut args = env::args();
    let argv0 = args.next().unwrap_or_else(|| "mf-serial".to_string());
    let Some(path) = args.next() else {
        eprintln!("usage: {argv0} <instance.in>");
        return ExitCode::from(1);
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
        gradient_step(&instance, &mut factors);
    }
    let recommendations = recommend(&instance, &factors);
    print!("{}", format_recommendations(&recommendations));
    ExitCode::SUCCESS
}
