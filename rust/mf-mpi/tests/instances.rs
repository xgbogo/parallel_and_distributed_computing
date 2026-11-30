
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::Duration;

fn instances_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../instances")
}

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_mf-mpi")
}

fn launch(np: i32, input: &Path, threads: Option<&str>) -> Output {
    let mut command = Command::new("timeout");
    command.args(["60", "mpirun", "--oversubscribe", "-np"]);
    command.arg(np.to_string());
    command.arg(bin());
    command.arg(input);
    command.env("OMPI_MCA_rmaps_base_oversubscribe", "1");
    command.env("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe");
    command.env_remove("OMP_NUM_THREADS");
    if let Some(threads) = threads {
        command.env("OMP_NUM_THREADS", threads);
    }
    command.output().expect("spawn mpirun")
}

fn without_extra_trailing_newline(expected: &str) -> &str {
    if expected.ends_with("\n\n") {
        &expected[..expected.len() - 1]
    } else {
        expected
    }
}

fn expect_out(np: i32, name: &str) {
    let input = instances_dir().join(format!("{name}.in"));
    let expected = std::fs::read_to_string(instances_dir().join(format!("{name}.out"))).unwrap();
    let output = launch(np, &input, None);
    assert_ne!(output.status.code(), Some(124), "{name} np={np} hung");
    assert_eq!(
        output.status.code(),
        Some(0),
        "{name} np={np} stderr {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_eq!(stdout, without_extra_trailing_newline(&expected), "{name} np={np}");
}

#[test]
fn every_instance_matches_at_one_two_and_four_processes() {
    for name in [
        "inst0",
        "inst1",
        "inst2",
        "inst30-40-10-2-10",
        "inst500-500-20-2-100",
        "inst1000-1000-100-2-30",
        "inst200-10000-50-100-300",
    ] {
        for np in [1, 2, 4] {
            expect_out(np, name);
        }
    }
}

#[test]
fn grid_shapes_and_empty_blocks() {
    for np in [3, 8, 9] {
        expect_out(np, "inst1000-1000-100-2-30");
    }
    expect_out(8, "inst0");
    expect_out(16, "inst0");
}

#[test]
fn repeated_launch_at_four_processes_is_byte_identical() {
    let input = instances_dir().join("inst1000-1000-100-2-30.in");
    let first = launch(4, &input, None);
    let second = launch(4, &input, None);
    assert_eq!(first.stdout, second.stdout);
    assert_eq!(first.status.code(), Some(0));
}

#[test]
fn thread_variable_does_not_change_the_output() {
    let input = instances_dir().join("inst0.in");
    let plain = launch(4, &input, None);
    let threaded = launch(4, &input, Some("8"));
    assert_eq!(plain.stdout, threaded.stdout);
    assert_eq!(plain.status.code(), Some(0));
}

#[test]
fn bad_inputs_abort_every_rank() {
    let missing_args = Command::new("timeout")
        .args(["30", "mpirun", "--oversubscribe", "-np", "4", bin()])
        .env("OMPI_MCA_rmaps_base_oversubscribe", "1")
        .env("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe")
        .output()
        .unwrap();
    assert_ne!(missing_args.status.code(), Some(0));
    assert_ne!(missing_args.status.code(), Some(124));

    let missing = launch(4, Path::new("/tmp/mf-mpi-missing.in"), None);
    assert_ne!(missing.status.code(), Some(0));
    assert_ne!(missing.status.code(), Some(124));

    let malformed = std::env::temp_dir().join("mf-mpi-malformed.in");
    std::fs::write(&malformed, "this is not\na valid instance\n").unwrap();
    let bad = launch(4, &malformed, None);
    assert_ne!(bad.status.code(), Some(0));
    assert_ne!(bad.status.code(), Some(124));
    let _ = Duration::from_secs(30);
}
