use std::path::{Path, PathBuf};
use std::process::Command;

fn repo_instances() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../instances")
}

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_mf-serial"))
        .args(args)
        .output()
        .expect("spawn mf-serial")
}

#[test]
fn every_instance_matches_its_out_file() {
    let dir = repo_instances();
    let mut inputs: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("in"))
        .collect();
    inputs.sort();
    assert!(inputs.len() >= 7, "expected the committed instances, found {inputs:?}");
    for input in inputs {
        let mut expected_path = input.clone();
        expected_path.set_extension("out");
        let expected = std::fs::read_to_string(&expected_path).unwrap();
        let output = run(&[input.to_str().unwrap()]);
        assert_eq!(
            output.status.code(),
            Some(0),
            "stderr {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert_eq!(
            stdout.split_whitespace().collect::<Vec<_>>(),
            expected.split_whitespace().collect::<Vec<_>>(),
            "mismatch for {}",
            input.display()
        );
        assert!(stdout.ends_with('\n'), "stdout for {} must end with a newline", input.display());
        assert!(
            !stdout.trim_end_matches('\n').contains("\n\n"),
            "stdout for {} has a blank line",
            input.display()
        );
    }
}

#[test]
fn missing_argument_exits_non_zero() {
    let output = run(&[]);
    assert_ne!(output.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&output.stderr).contains("usage:"));
    assert!(output.stdout.is_empty());
}

#[test]
fn missing_file_exits_non_zero() {
    let output = run(&["/tmp/mf-does-not-exist.in"]);
    assert_ne!(output.status.code(), Some(0));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("readInput:"));
    assert!(stderr.contains("could not open"));
    assert!(output.stdout.is_empty());
}

#[test]
fn malformed_file_exits_non_zero() {
    let path = std::env::temp_dir().join("mf-serial-malformed.in");
    std::fs::write(&path, "this is not\na valid instance\n").unwrap();
    let output = run(&[path.to_str().unwrap()]);
    assert_ne!(output.status.code(), Some(0));
    assert!(output.stdout.is_empty());
    let _ = Path::new(&path);
}
