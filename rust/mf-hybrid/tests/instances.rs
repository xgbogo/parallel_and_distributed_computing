use std::path::{Path, PathBuf};
use std::process::Command;

fn instances_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../instances")
}

fn hybrid() -> &'static str {
    env!("CARGO_BIN_EXE_mf-hybrid")
}

fn launch(bin: &str, np: i32, input: &Path, threads: &str) -> std::process::Output {
    Command::new("timeout")
        .args(["90", "mpirun", "--oversubscribe", "--bind-to", "none", "-np"])
        .arg(np.to_string())
        .arg(bin)
        .arg(input)
        .env("OMPI_MCA_rmaps_base_oversubscribe", "1")
        .env("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe")
        .env("OMP_NUM_THREADS", threads)
        .output()
        .expect("spawn mpirun")
}

fn tokens(bytes: &[u8]) -> Vec<String> {
    String::from_utf8_lossy(bytes)
        .split_whitespace()
        .map(str::to_string)
        .collect()
}

#[test]
fn two_threads_match_every_out_file() {
    for name in [
        "inst0",
        "inst1",
        "inst2",
        "inst30-40-10-2-10",
        "inst500-500-20-2-100",
        "inst1000-1000-100-2-30",
        "inst200-10000-50-100-300",
    ] {
        let input = instances_dir().join(format!("{name}.in"));
        let expected = std::fs::read_to_string(instances_dir().join(format!("{name}.out"))).unwrap();
        let output = launch(hybrid(), 2, &input, "2");
        assert_ne!(output.status.code(), Some(124), "{name} hung");
        assert_eq!(output.status.code(), Some(0), "{name} {}", String::from_utf8_lossy(&output.stderr));
        assert_eq!(
            tokens(&output.stdout),
            expected.split_whitespace().map(str::to_string).collect::<Vec<_>>(),
            "{name}"
        );
    }
}

#[test]
fn one_thread_matches_mf_mpi() {
    let mpi = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../target/release/mf-mpi");
    if !mpi.exists() {
        let status = Command::new("cargo")
            .args(["build", "--release", "-p", "mf-mpi", "--manifest-path"])
            .arg(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../Cargo.toml"))
            .status()
            .unwrap();
        assert!(status.success());
    }
    let mpi = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../target/release/mf-mpi");
    for name in ["inst0", "inst500-500-20-2-100"] {
        let input = instances_dir().join(format!("{name}.in"));
        for np in [1, 4] {
            let pure = launch(mpi.to_str().unwrap(), np, &input, "1");
            let hybrid = launch(hybrid(), np, &input, "1");
            assert_eq!(pure.status.code(), Some(0));
            assert_eq!(hybrid.stdout, pure.stdout, "{name} np={np}");
        }
    }
}

#[test]
fn empty_blocks_with_two_threads_match_inst0() {
    let input = instances_dir().join("inst0.in");
    let expected = std::fs::read_to_string(instances_dir().join("inst0.out")).unwrap();
    let output = launch(hybrid(), 8, &input, "2");
    assert_ne!(output.status.code(), Some(124));
    assert_eq!(String::from_utf8(output.stdout).unwrap(), expected);
}

#[test]
fn unset_thread_count_matches_one_thread() {
    let input = instances_dir().join("inst0.in");
    let unset = Command::new("timeout")
        .args(["60", "mpirun", "--oversubscribe", "-np", "2", hybrid(), input.to_str().unwrap()])
        .env("OMPI_MCA_rmaps_base_oversubscribe", "1")
        .env("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe")
        .env_remove("OMP_NUM_THREADS")
        .output()
        .unwrap();
    let one = launch(hybrid(), 2, &input, "1");
    assert_eq!(unset.stdout, one.stdout);
}
