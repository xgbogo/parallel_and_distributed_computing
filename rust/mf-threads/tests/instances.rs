use std::path::PathBuf;
use std::process::Command;

fn instances() -> Vec<PathBuf> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../instances");
    let mut inputs: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("in"))
        .collect();
    inputs.sort();
    inputs
}

fn run(input: &str, threads: Option<&str>) -> std::process::Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_mf-threads"));
    command.arg(input).env_remove("OMP_NUM_THREADS");
    if let Some(threads) = threads {
        command.env("OMP_NUM_THREADS", threads);
    }
    command.output().expect("spawn mf-threads")
}

fn without_extra_trailing_newline(expected: &str) -> &str {
    if expected.ends_with("\n\n") {
        &expected[..expected.len() - 1]
    } else {
        expected
    }
}

#[test]
fn default_and_explicit_counts_match_every_out_file() {
    for input in instances() {
        let mut expected_path = input.clone();
        expected_path.set_extension("out");
        let expected = std::fs::read_to_string(&expected_path).unwrap();
        let path = input.to_str().unwrap();
        for threads in [None, Some("1"), Some("2"), Some("4")] {
            let output = run(path, threads);
            assert_eq!(output.status.code(), Some(0), "{threads:?}");
            let stdout = String::from_utf8(output.stdout).unwrap();
            assert_eq!(stdout, without_extra_trailing_newline(&expected), "{path} {threads:?}");
        }
    }
}

#[test]
fn one_thread_matches_mf_serial_stdout() {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../Cargo.toml");
    let release = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../target/release/mf-serial");
    let debug = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../target/debug/mf-serial");
    let serial = if release.exists() {
        release
    } else if debug.exists() {
        debug
    } else {
        let status = Command::new("cargo")
            .args(["build", "-p", "mf-serial", "--manifest-path"])
            .arg(&manifest)
            .status()
            .unwrap();
        assert!(status.success());
        debug
    };
    for input in instances() {
        let path = input.to_str().unwrap();
        let serial_out = Command::new(&serial).arg(path).output().unwrap();
        let threaded = run(path, Some("1"));
        assert_eq!(threaded.stdout, serial_out.stdout);
    }
}

#[test]
fn a_bad_thread_count_exits_non_zero() {
    let input = instances().remove(0);
    let output = run(input.to_str().unwrap(), Some("0"));
    assert_ne!(output.status.code(), Some(0));
    assert!(output.stdout.is_empty());
}
