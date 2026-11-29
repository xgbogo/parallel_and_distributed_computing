# Hybrid Rust solver implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship `rust/mf-hybrid`, an MPI solver that also splits each rank's non-zeros across threads, matching every `instances/*.out` file and matching `mf-mpi` byte for byte at one thread.

**Architecture:** The process grid, scatter, all-reduce, and print path are the `mf-mpi` driver. The local gradient loop is replaced by the static chunk fold from `mf-threads`. Threads join before any MPI call. One thread uses the same sequential local loop as `mf-mpi`, so the numbers that enter the all-reduce match.

**Tech Stack:** Rust edition 2021, `mpi` 0.8.2 with default features off, `std::thread::scope`. `MPI_Init_thread` requests `Threading::Funneled`.

## Global Constraints

- Recommendations match `instances/<name>.out`.
- Unset `OMP_NUM_THREADS` means one thread per rank.
- MPI calls run on the main thread, after `thread::scope` has joined.
- `dL` is reduced on the row communicator and `dR` on the column communicator.
- The package depends on `mf-core` and `mpi`. It does not depend on `mf-mpi` or `mf-threads`.
- Empty blocks (`u_local == 0` or `i_local == 0`) skip the threaded loop and skip the empty all-reduce, the same rule as `mf-mpi`.

---

### Task 1: Hybrid binary

**Files:**
- Create: `rust/mf-hybrid/Cargo.toml`
- Create: `rust/mf-hybrid/src/main.rs`
- Modify: `rust/Cargo.toml` members list, append `"mf-hybrid"`
- Test: `rust/mf-hybrid/tests/instances.rs` (Task 2)

**Interfaces:**
- Consumes: the finished `rust/mf-mpi/src/main.rs` as the file to copy, plus `Cell`, `LocalChoice`, `load_instance`, and the other `mf_core` names that file already imports
- Produces: binary `mf-hybrid` and `fn local_partials(cell: &Cell, l: &[f64], r: &[f64], features: i32, alpha: f64, threads: usize) -> (Vec<f64>, Vec<f64>)`

- [ ] **Step 1: Copy the MPI driver and retarget it**

Create `rust/mf-hybrid/Cargo.toml`:

```toml
[package]
name = "mf-hybrid"
version = "0.1.0"
edition = "2021"
publish = false

[[bin]]
name = "mf-hybrid"
path = "src/main.rs"

[dependencies]
mf-core = { path = "../mf-core" }
mpi = { version = "0.8.2", default-features = false }
```

Add `"mf-hybrid"` to the workspace members.

Copy `rust/mf-mpi/src/main.rs` to `rust/mf-hybrid/src/main.rs`. Then apply these four edits to the copy.

Edit 1. Replace `mpi::initialize()` with a funneled init. Add `use mpi::Threading;` at the top.

```rust
let (universe, provided) = mpi::initialize_with_threading(Threading::Funneled).expect("MPI_Init_thread");
let world = universe.world();
let rank = world.rank();
let threads = match thread_count(provided, rank) {
    Ok(threads) => threads,
    Err(message) => {
        if rank == 0 {
            eprintln!("{message}");
        }
        world.abort(1);
    }
};
```

Delete the later `let rank = world.rank();` that the copy still has, so `rank` is bound once.

Edit 2. Add this function above `main`. `Threading` is compared with `==`.

```rust
fn thread_count(provided: mpi::Threading, rank: i32) -> Result<usize, &'static str> {
    if provided != mpi::Threading::Funneled && provided != mpi::Threading::Serialized && provided != mpi::Threading::Multiple {
        if rank == 0 && std::env::var_os("OMP_NUM_THREADS").is_some() {
            eprintln!("mf-hybrid: MPI lacks THREAD_FUNNELED; running one thread");
        }
        return Ok(1);
    }
    match std::env::var("OMP_NUM_THREADS") {
        Err(_) => Ok(1),
        Ok(value) if value.is_empty() => Ok(1),
        Ok(value) => value
            .parse::<usize>()
            .ok()
            .filter(|count| *count >= 1)
            .ok_or("mf-hybrid: OMP_NUM_THREADS must be a positive integer"),
    }
}

fn local_partials(
    cell: &mf_core::Cell,
    l: &[f64],
    r: &[f64],
    features: i32,
    alpha: f64,
    threads: usize,
) -> (Vec<f64>, Vec<f64>) {
    let features = features as usize;
    let i_local = cell.i_local as usize;
    let l_len = cell.u_local as usize * features;
    let r_len = features * i_local;
    if l_len == 0 || r_len == 0 || cell.local_user.is_empty() {
        return (vec![0.0; l_len], vec![0.0; r_len]);
    }
    let threads = threads.max(1).min(cell.local_user.len());
    if threads == 1 {
        let mut dl = vec![0.0; l_len];
        let mut dr = vec![0.0; r_len];
        for index in 0..cell.local_user.len() {
            let user = cell.local_user[index] as usize;
            let item = cell.local_item[index] as usize;
            let mut prediction = 0.0;
            for feature in 0..features {
                prediction += l[user * features + feature] * r[feature * i_local + item];
            }
            let delta = cell.value[index] - prediction;
            for feature in 0..features {
                dl[user * features + feature] += alpha * (2.0 * delta * r[feature * i_local + item]);
                dr[feature * i_local + item] += alpha * (2.0 * delta * l[user * features + feature]);
            }
        }
        return (dl, dr);
    }
    let nnz = cell.local_user.len();
    let chunk = nnz.div_ceil(threads);
    let mut partial_l: Vec<Vec<f64>> = (0..threads).map(|_| vec![0.0; l_len]).collect();
    let mut partial_r: Vec<Vec<f64>> = (0..threads).map(|_| vec![0.0; r_len]).collect();
    std::thread::scope(|scope| {
        let mut parts_l = partial_l.iter_mut();
        let mut parts_r = partial_r.iter_mut();
        let mut handles = Vec::new();
        for thread in 0..threads {
            let start = thread * chunk;
            let end = ((thread + 1) * chunk).min(nnz);
            let dl = parts_l.next().unwrap();
            let dr = parts_r.next().unwrap();
            handles.push(scope.spawn(move || {
                for index in start..end {
                    let user = cell.local_user[index] as usize;
                    let item = cell.local_item[index] as usize;
                    let mut prediction = 0.0;
                    for feature in 0..features {
                        prediction += l[user * features + feature] * r[feature * i_local + item];
                    }
                    let delta = cell.value[index] - prediction;
                    for feature in 0..features {
                        dl[user * features + feature] +=
                            alpha * (2.0 * delta * r[feature * i_local + item]);
                        dr[feature * i_local + item] +=
                            alpha * (2.0 * delta * l[user * features + feature]);
                    }
                }
            }));
        }
        for handle in handles {
            handle.join().expect("hybrid gradient chunk");
        }
    });
    let mut dl = vec![0.0; l_len];
    let mut dr = vec![0.0; r_len];
    for thread in 0..threads {
        for index in 0..l_len {
            dl[index] += partial_l[thread][index];
        }
        for index in 0..r_len {
            dr[index] += partial_r[thread][index];
        }
    }
    (dl, dr)
}
```

Edit 3. Replace the in-loop local accumulation (the block that fills `dl` and `dr` from `cell.local_user`) with:

```rust
let (dl, dr) = local_partials(&cell, &factors.l, &factors.r, features, alpha, threads);
let dl = allreduce_sum(&row_comm, &dl);
let dr = allreduce_sum(&col_comm, &dr);
```

Leave the following loops that add `dl` into `factors.l` and `dr` into `factors.r` unchanged. Delete the old `let (mut dl, mut dr) = ...` and the old `if l_len > 0` loop so the names are bound once.

Edit 4. Replace the strings `mf-mpi` with `mf-hybrid` in the usage line, the read-error line, and the verbose line. Extend the verbose line:

```rust
eprintln!("mf-hybrid: grid {pr}x{pc}, {threads} thread(s)/rank");
```

- [ ] **Step 2: Build**

Run: `cargo build -p mf-hybrid --manifest-path rust/Cargo.toml`

Expected: the binary links. The only behaviour difference from `mf-mpi` inside the iteration is `local_partials`.

- [ ] **Step 3: Commit**

```bash
git add rust/Cargo.toml rust/mf-hybrid/Cargo.toml rust/mf-hybrid/src/main.rs
git commit -m "feat(rust): add the MPI and threads hybrid solver"
```

---

### Task 2: Oracle against the reference files and against pure MPI

**Files:**
- Create: `rust/mf-hybrid/tests/instances.rs`
- Create: `rust/mf-hybrid/README.md`
- Test: `rust/mf-hybrid/tests/instances.rs`

**Interfaces:**
- Consumes: binaries `mf-hybrid` and `mf-mpi`
- Produces: the three tests below

- [ ] **Step 1: Write the failing test**

Create `rust/mf-hybrid/tests/instances.rs`:

```rust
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
        assert_eq!(String::from_utf8(output.stdout).unwrap(), expected, "{name}");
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
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test -p mf-hybrid --manifest-path rust/Cargo.toml --release --test instances one_thread -- --nocapture`

Expected: FAIL if the local loop diverges from `mf-mpi` at one thread. A passing result on the first run is acceptable when the copy is exact; then run the full suite in Step 4 rather than inventing a failure.

- [ ] **Step 3: Write the README**

Create `rust/mf-hybrid/README.md`:

```markdown
# mf-hybrid

MPI processes on the same 2D grid as `mf-mpi`, with threads inside each rank.

```sh
cargo build --release --manifest-path rust/Cargo.toml -p mf-hybrid
OMP_NUM_THREADS=2 mpirun --bind-to none -np 2 ./rust/target/release/mf-hybrid instances/inst0.in
```

Unset `OMP_NUM_THREADS` runs one thread per rank. The local gradient is split into that many contiguous chunks of the rank's non-zeros. The chunks are added in chunk order on the main thread, and only then does that thread call the row and column all-reduces. `--bind-to none` keeps OpenMPI from pinning every thread of a rank to one core.

## Memory per rank

The pure-MPI table in `rust/mf-mpi/README.md` still applies. On top of it, a run with `T` threads keeps `T` private copies of the local `dL` and `dR` for the duration of the local loop. Each copy is `u_local * features + features * i_local` doubles. The copies are dropped before the all-reduce.
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `cargo test -p mf-hybrid --manifest-path rust/Cargo.toml --release --test instances -- --nocapture`

Expected: PASS. `two_threads_match_every_out_file` and `one_thread_matches_mf_mpi` are the acceptance checks. If two threads mismatch a `.out` file, the bug is in the chunk fold or in a missing join before `allreduce_sum`, not in the grid.

- [ ] **Step 5: Commit**

```bash
git add rust/mf-hybrid
git commit -m "test(rust): check the hybrid solver against the reference files and pure MPI"
```
