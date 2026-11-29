# Threaded Rust solver implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship `rust/mf-threads`, a shared-memory solver whose stdout matches every `instances/*.out` file at 1, 2, and 4 threads.

**Architecture:** One thread calls `mf_core::gradient_step`, so that configuration is the serial loop. More than one thread splits the observed entries into contiguous chunks, accumulates a private gradient in each chunk, and folds those gradients into `L` and `R` in chunk-index order. The fold association differs from the serial loop; the acceptance test is the `.out` file, the same bar the OpenMP solver already meets.

**Tech Stack:** Rust edition 2021, `std::thread::scope`. No rayon. `OMP_NUM_THREADS` selects the count and defaults to 1.

## Global Constraints

- Recommendations match `instances/<name>.out` byte for byte at every thread count this plan tests.
- Unset `OMP_NUM_THREADS` means one thread.
- A non-integer or non-positive `OMP_NUM_THREADS` prints `mf-threads: OMP_NUM_THREADS must be a positive integer` to stderr and exits 1.
- The package does not depend on `mf-serial` or on any MPI crate.
- Factor initialisation and the argmax stay the `mf-core` functions from the serial plan.

---

### Task 1: Chunked gradient step

**Files:**
- Create: `rust/mf-threads/Cargo.toml`
- Create: `rust/mf-threads/src/lib.rs`
- Create: `rust/mf-threads/src/step.rs`
- Modify: `rust/Cargo.toml` members list, append `"mf-threads"`
- Test: `rust/mf-threads/src/step.rs`

**Interfaces:**
- Consumes: `mf_core::Instance`, `mf_core::Factors`, `mf_core::gradient_step`, `mf_core::initial_factors`, `mf_core::parse_instance`, `mf_core::recommend`
- Produces: `mf_threads::gradient_step_threaded(instance: &Instance, factors: &mut Factors, threads: usize)`

`threads == 0` is treated as 1. `threads == 1` calls `mf_core::gradient_step` and returns.

- [ ] **Step 1: Write the failing test**

Create `rust/mf-threads/Cargo.toml`:

```toml
[package]
name = "mf-threads"
version = "0.1.0"
edition = "2021"
publish = false

[dependencies]
mf-core = { path = "../mf-core" }
```

Create `rust/mf-threads/src/lib.rs`:

```rust
mod step;

pub use step::gradient_step_threaded;
```

Create `rust/mf-threads/src/step.rs`:

```rust
use mf_core::{Factors, Instance};

pub fn gradient_step_threaded(instance: &Instance, factors: &mut Factors, threads: usize) {
    let _ = (instance, factors, threads);
}

#[cfg(test)]
mod tests {
    use super::gradient_step_threaded;
    use mf_core::{format_recommendations, gradient_step, initial_factors, load_instance, recommend};

    fn instances_dir() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../instances")
    }

    fn inst0() -> mf_core::Instance {
        load_instance(instances_dir().join("inst0.in").to_str().unwrap()).unwrap()
    }

    #[test]
    fn one_thread_matches_the_serial_step_bit_for_bit() {
        let instance = inst0();
        let mut serial = initial_factors(instance.users, instance.items, instance.features);
        let mut threaded = serial.clone();
        gradient_step(&instance, &mut serial);
        gradient_step_threaded(&instance, &mut threaded, 1);
        assert_eq!(serial.l, threaded.l);
        assert_eq!(serial.r, threaded.r);
    }

    #[test]
    fn four_threads_recommend_the_inst0_reference() {
        let instance = inst0();
        let mut factors = initial_factors(instance.users, instance.items, instance.features);
        for _ in 0..instance.iterations {
            gradient_step_threaded(&instance, &mut factors, 4);
        }
        let expected = std::fs::read_to_string(instances_dir().join("inst0.out")).unwrap();
        assert_eq!(format_recommendations(&recommend(&instance, &factors)), expected);
    }
}
```

Add `"mf-threads"` to the workspace members.

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test -p mf-threads --manifest-path rust/Cargo.toml -- --nocapture`

Expected: FAIL. The one-thread factors stay at their initial values, and the four-thread text does not match `instances/inst0.out`.

- [ ] **Step 3: Implement the static split**

Replace `gradient_step_threaded`:

```rust
pub fn gradient_step_threaded(instance: &Instance, factors: &mut Factors, threads: usize) {
    let threads = threads.max(1);
    if threads == 1 {
        mf_core::gradient_step(instance, factors);
        return;
    }
    let features = instance.features as usize;
    let items = instance.items as usize;
    let alpha = instance.convergence;
    let nnz = instance.user_index.len();
    let l_len = factors.l.len();
    let r_len = factors.r.len();

    let mut delta = vec![0.0; nnz];
    for index in 0..nnz {
        let user = instance.user_index[index] as usize;
        let item = instance.item_index[index] as usize;
        let mut prediction = 0.0;
        for feature in 0..features {
            prediction += factors.l[user * features + feature] * factors.r[feature * items + item];
        }
        delta[index] = instance.value[index] - prediction;
    }

    let chunk = nnz.div_ceil(threads);
    let mut partial_l = vec![vec![0.0; l_len]; threads];
    let mut partial_r = vec![vec![0.0; r_len]; threads];
    let l_snapshot = factors.l.clone();
    let r_snapshot = factors.r.clone();

    std::thread::scope(|scope| {
        let handles: Vec<_> = partial_l
            .iter_mut()
            .zip(partial_r.iter_mut())
            .enumerate()
            .map(|(thread, (dl, dr))| {
                let start = thread * chunk;
                let end = ((thread + 1) * chunk).min(nnz);
                let delta = &delta;
                let user_index = &instance.user_index;
                let item_index = &instance.item_index;
                let l_snapshot = &l_snapshot;
                let r_snapshot = &r_snapshot;
                scope.spawn(move || {
                    for index in start..end {
                        let user = user_index[index] as usize;
                        let item = item_index[index] as usize;
                        for feature in 0..features {
                            dl[user * features + feature] +=
                                alpha * (2.0 * delta[index] * r_snapshot[feature * items + item]);
                            dr[feature * items + item] +=
                                alpha * (2.0 * delta[index] * l_snapshot[user * features + feature]);
                        }
                    }
                })
            })
            .collect();
        for handle in handles {
            handle.join().expect("gradient chunk");
        }
    });

    for thread in 0..threads {
        for index in 0..l_len {
            factors.l[index] += partial_l[thread][index];
        }
        for index in 0..r_len {
            factors.r[index] += partial_r[thread][index];
        }
    }
}
```

`zip` of the two `iter_mut()` adapters is what lets `thread::scope` accept the two mutable partials. Indexing `partial_l[thread]` inside the loop does not compile: the handle stores the mutable borrow for the whole scope, so the next iteration cannot borrow the vector again.

- [ ] **Step 4: Run the test to verify it passes**

Run: `cargo test -p mf-threads --manifest-path rust/Cargo.toml --release -- --nocapture`

Expected: PASS. The four-thread test runs 5000 iterations; use `--release`.

- [ ] **Step 5: Commit**

```bash
git add rust/Cargo.toml rust/mf-threads
git commit -m "feat(rust): add a deterministic multi-thread gradient step"
```

---

### Task 2: Threaded binary and instance oracle

**Files:**
- Modify: `rust/mf-threads/Cargo.toml` to add a `[[bin]]` named `mf-threads`
- Create: `rust/mf-threads/src/main.rs`
- Create: `rust/mf-threads/tests/instances.rs`
- Create: `rust/mf-threads/README.md`
- Test: `rust/mf-threads/tests/instances.rs`

**Interfaces:**
- Consumes: `gradient_step_threaded`, `load_instance`, `initial_factors`, `recommend`, `format_recommendations`
- Produces: binary `mf-threads`. Thread count is `thread_count() -> usize`, which reads `OMP_NUM_THREADS`.

- [ ] **Step 1: Write the failing test**

Add this to `rust/mf-threads/Cargo.toml`:

```toml
[[bin]]
name = "mf-threads"
path = "src/main.rs"
```

Create an empty `fn main() {}` at `rust/mf-threads/src/main.rs`.

Create `rust/mf-threads/tests/instances.rs`:

```rust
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
            assert_eq!(String::from_utf8(output.stdout).unwrap(), expected, "{path} {threads:?}");
        }
    }
}

#[test]
fn one_thread_matches_mf_serial_stdout() {
    let serial = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../target/debug/mf-serial");
    // The integration test builds this package. Build the sibling binary first if it is absent.
    if !serial.exists() {
        let status = Command::new("cargo")
            .args(["build", "-p", "mf-serial", "--manifest-path"])
            .arg(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../Cargo.toml"))
            .status()
            .unwrap();
        assert!(status.success());
    }
    let serial = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../target/debug/mf-serial");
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
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test -p mf-threads --manifest-path rust/Cargo.toml --test instances -- --nocapture`

Expected: FAIL. The empty `main` prints nothing.

- [ ] **Step 3: Implement the binary**

Replace `rust/mf-threads/src/main.rs`:

```rust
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
```

`thread_count` must be available to the library tests as well if you want a unit test; the integration test above covers it through the binary. Keep the function in `main.rs`.

Create `rust/mf-threads/README.md`:

```markdown
# mf-threads

Shared-memory matrix factorisation. One process, several threads.

```sh
cargo build --release --manifest-path rust/Cargo.toml -p mf-threads
OMP_NUM_THREADS=4 ./rust/target/release/mf-threads instances/inst0.in
```

Unset `OMP_NUM_THREADS` runs one thread and calls the serial gradient loop. A count above one splits the observed entries into that many contiguous chunks, accumulates a private gradient per chunk, and adds the chunks back in chunk order. The recommendation scan is the serial argmax in `mf-core`.

This package does not use MPI. Its timings go to `compare/data/same-host/rust/comparison.omp.csv`. The file `compare/data/comparison.omp.csv` stays the C++ OpenMP measurement.
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `cargo test -p mf-threads --manifest-path rust/Cargo.toml --release -- --nocapture`

Expected: PASS for the library tests and the instance oracle at 1, 2, and 4 threads.

The debug binary path in `one_thread_matches_mf_serial_stdout` points at `target/debug`. When the suite is run with `--release`, change that assertion's path to `target/release/mf-serial`, or skip the sibling comparison under release and run it once without `--release` after `cargo build -p mf-serial`. Do not weaken the `.out` comparison.

- [ ] **Step 5: Commit**

```bash
git add rust/mf-threads
git commit -m "feat(rust): add the shared-memory solver"
```
