# Rust cutover implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the Rust workspace the build CI, the benchmark, and the README describe, and remove the C++ solver sources once those binaries already match `instances/*.out`.

**Architecture:** No new numerical code. The four crates from the earlier plans stay. Course reports, instance files, `compare/scripts/graphs.R`'s CSV names, and the committed timing CSVs stay. The CSVs keep describing the C++ measurement at commit `54b0739`.

**Tech Stack:** GitHub Actions, `cargo test --workspace`, the existing Python benchmark and R plots.

## Global Constraints

- Do not edit `compare/data/comparison.*.csv`, `compare/data/benchmark-config.json`, or `compare/plots/*.png` in this plan. Those files are the C++ measurement on the 10-core macOS host.
- CSV filenames stay `comparison.serial.csv`, `comparison.omp.csv`, `comparison.mpi.csv`, `comparison.hybrid.csv`. The `omp` file is produced by `mf-threads`.
- Reports under `serial/report`, `omp/report`, `mpi/report`, and `mpi-hybrid/report` stay, including their PDFs and TeX.
- `instances/` stays.
- Delete C++ sources only after `cargo test --workspace --release` passes.

---

### Task 1: Point CI and the benchmark command at the Rust binaries

**Files:**
- Modify: `.github/workflows/tests.yml`
- Modify: `.github/workflows/benchmark.yml`
- Modify: `compare/scripts/benchmark.py` (default binary paths and the variant descriptions only)
- Modify: `compare/scripts/graphs.R` (the comment on line 13 only)
- Test: `cargo test --manifest-path rust/Cargo.toml --workspace --release`

**Interfaces:**
- Consumes: binaries `mf-serial`, `mf-threads`, `mf-mpi`, `mf-hybrid`
- Produces: a tests workflow whose only job is the Rust workspace, and a benchmark workflow that builds those four release binaries

- [ ] **Step 1: Confirm the workspace already passes**

Run: `cargo test --manifest-path rust/Cargo.toml --workspace --release -- --nocapture`

Expected: PASS. If it does not, stop this plan and fix the earlier plan that owns the failing crate.

- [ ] **Step 2: Replace the tests workflow**

Replace `.github/workflows/tests.yml` with:

```yaml
name: tests

on:
  push:
    branches: [master]
  pull_request:
  workflow_dispatch:

concurrency:
  group: tests-${{ github.ref }}
  cancel-in-progress: true

jobs:
  test:
    name: rust
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Install MPI and bindgen dependencies
        run: |
          sudo apt-get update
          sudo apt-get install -y --no-install-recommends \
            libopenmpi-dev openmpi-bin libclang-dev pkg-config

      - uses: dtolnay/rust-toolchain@stable

      - name: Test
        run: cargo test --manifest-path rust/Cargo.toml --workspace --release -- --nocapture
```

- [ ] **Step 3: Replace the benchmark build step**

In `.github/workflows/benchmark.yml`, replace the "Install dependencies" apt line so it also installs `libclang-dev` and `pkg-config`, and add a Rust toolchain step. Replace the "Build serial, omp, mpi (-O3)" step with:

```yaml
      - uses: dtolnay/rust-toolchain@stable

      - name: Build the four Rust solvers
        run: cargo build --release --manifest-path rust/Cargo.toml --workspace

      - name: Run benchmark
        env:
          SERIAL_BIN: ${{ github.workspace }}/rust/target/release/mf-serial
          OMP_BIN: ${{ github.workspace }}/rust/target/release/mf-threads
          MPI_BIN: ${{ github.workspace }}/rust/target/release/mf-mpi
          HYBRID_BIN: ${{ github.workspace }}/rust/target/release/mf-hybrid
          REPS: ${{ github.event.inputs.reps || '3' }}
        run: python3 compare/scripts/benchmark.py
```

Leave the plot, artifact, and commit steps as they are. The workflow stays `workflow_dispatch` only, and it still does not commit unless the dispatch input says so.

- [ ] **Step 4: Point the benchmark script's defaults at the Rust binaries**

In `compare/scripts/benchmark.py`, replace the four default paths:

```python
SERIAL = env("SERIAL_BIN", os.path.join(ROOT, "rust/target/release/mf-serial"))
OMP = env("OMP_BIN", os.path.join(ROOT, "rust/target/release/mf-threads"))
MPI = env("MPI_BIN", os.path.join(ROOT, "rust/target/release/mf-mpi"))
HYBRID = env("HYBRID_BIN", os.path.join(ROOT, "rust/target/release/mf-hybrid"))
```

In the `variants` dict inside `write_config`, use these strings:

```python
"serial": "Rust mf-serial, one thread",
"omp": "Rust mf-threads, numberOfThreads is threads",
"mpi": "Rust mf-mpi, numberOfThreads is processes",
"hybrid": "Rust mf-hybrid, numberOfThreads is processes at %d thread(s) per rank" % HYBRID_THREADS,
```

In `compare/scripts/graphs.R`, replace the comment that names OpenMP with:

```r
# "omp" is the Rust thread solver. "hybrid" is MPI plus threads (see benchmark-config.json).
```

Leave the `programs <- c("serial", "omp", "mpi", "hybrid")` vector unchanged.

- [ ] **Step 5: Commit**

```bash
git add .github/workflows/tests.yml .github/workflows/benchmark.yml compare/scripts/benchmark.py compare/scripts/graphs.R
git commit -m "ci: build and test the Rust solvers"
```

---

### Task 2: README, variant pointers, and the solver-variants spec

**Files:**
- Modify: `README.md`
- Modify: `mpi/README.md`
- Modify: `mpi-hybrid/README.md`
- Modify: `openspec/specs/solver-variants/spec.md`
- Test: the README commands are the ones Task 1's workflow runs; no new test binary

**Interfaces:**
- Consumes: the crate READMEs written by the earlier plans
- Produces: a root README whose build block compiles the workspace

- [ ] **Step 1: Replace the root README's variant and build sections**

Replace `README.md` with:

```markdown
# Matrix factorisation recommender

- [x] Serial
- [x] Shared-memory threads
- [x] MPI
- [x] MPI hybrid

A sparse user-item matrix is approximated by two dense factors. One factor has a row per user, and the other has a column per item. Gradient descent fits both factors on the observed entries. Their product gives one recommended item index per user.

The solvers are Rust crates under `rust/`. They read the instance files in `instances/` and print one item index per user, matching the sibling `.out` file.

## The four variants

- Serial (`rust/mf-serial`) is the one-process baseline.
- Threads (`rust/mf-threads`) runs the same factorisation on shared-memory threads. `OMP_NUM_THREADS` sets the count and defaults to 1.
- MPI (`rust/mf-mpi`) splits the factors across processes on a 2D grid. It does not read `OMP_NUM_THREADS`.
- Hybrid (`rust/mf-hybrid`) keeps that grid and adds threads inside each process. The default is one thread per rank.

Each crate has its own README with the build line and the memory bound for the distributed solvers.

## What the speedup plot shows

![Speedup versus serial](compare/plots/speedup.line.png)

The committed CSVs and plots are the C++ measurement at commit `54b0739` on the 10-core macOS host recorded in `compare/data/benchmark-config.json`. They are not timings of the Rust binaries. Regenerating them is a local run of `compare/scripts/benchmark.py` on a machine you are willing to publish, after `cargo build --release --manifest-path rust/Cargo.toml --workspace`. The plot script still reads `comparison.serial.csv`, `comparison.omp.csv`, `comparison.mpi.csv`, and `comparison.hybrid.csv`. The `omp` file is the thread solver.

Speedup in the plot is the serial end-to-end wall-clock time divided by that run's end-to-end wall-clock time. Each time is the minimum of 3 repetitions. The shortest time in the files is 0.9928 s, pure MPI at 8 processes on `inst1000-1000-100-2-30`. The serial time on that instance is 4.4795 s. Pure MPI on `inst500-500-20-2-100` takes 2.6578 s at 4 processes and 3.3022 s at 8. A hybrid point uses the process count multiplied by `hybridThreadsPerRank`. The config records that multiplier as 2. Every row records `resultsAreCorrect` as 0. That column counts recommendations that differ from the instance `.out` file. A value of 0 means no mismatches.

## Build and run

```sh
cargo build --release --manifest-path rust/Cargo.toml --workspace
./rust/target/release/mf-serial instances/inst0.in
OMP_NUM_THREADS=4 ./rust/target/release/mf-threads instances/inst0.in
mpirun -np 4 ./rust/target/release/mf-mpi instances/inst0.in
OMP_NUM_THREADS=2 mpirun --bind-to none -np 2 ./rust/target/release/mf-hybrid instances/inst0.in
```

The MPI crates need a system MPI, `libclang`, and `pkg-config` so the `mpi` crate can build. `cargo test --manifest-path rust/Cargo.toml --workspace --release` is the check CI runs.

## Write-ups

The course reports describe the algorithm and the original C++ measurements. The running code is the Rust workspace.

- [Serial report](serial/report/main.pdf)
- [OpenMP report](omp/report/main.pdf)
- [Pure MPI report](mpi/report/main.pdf) and [the Rust MPI crate](rust/mf-mpi/README.md)
- [Hybrid report](mpi-hybrid/report/main.pdf) and [the Rust hybrid crate](rust/mf-hybrid/README.md)
```

- [ ] **Step 2: Replace the old MPI READMEs with pointers**

Replace `mpi/README.md` with:

```markdown
# mpi

The pure MPI solver is the Rust crate [`rust/mf-mpi`](../rust/mf-mpi/README.md). This directory keeps the course report in `report/`.
```

Replace `mpi-hybrid/README.md` with:

```markdown
# mpi-hybrid

The hybrid solver is the Rust crate [`rust/mf-hybrid`](../rust/mf-hybrid/README.md). This directory keeps the course report in `report/`.
```

- [ ] **Step 3: Record the shared library in the solver-variants spec**

Append this requirement to `openspec/specs/solver-variants/spec.md`:

```markdown
### Requirement: Variant crates share a library and no variant sources

The Rust workspace SHALL put the parser, the POSIX generator, factor initialisation, the serial gradient step, and the pure grid helpers in `rust/mf-core`. A variant crate SHALL depend on `mf-core` and SHALL NOT depend on another variant crate. The parallel gradient step of each variant SHALL live in that variant's crate.

#### Scenario: Removing one variant crate

- **WHEN** one of `mf-serial`, `mf-threads`, `mf-mpi`, or `mf-hybrid` is removed from the workspace
- **THEN** the other three variant crates still build against `mf-core`

#### Scenario: A gradient change stays in one crate

- **WHEN** the MPI partial-gradient loop changes
- **THEN** the serial direct-update loop in `mf-core` is unchanged
```

- [ ] **Step 4: Commit**

```bash
git add README.md mpi/README.md mpi-hybrid/README.md openspec/specs/solver-variants/spec.md
git commit -m "docs: describe the Rust solvers as the build"
```

---

### Task 3: Remove the C++ solver sources

**Files:**
- Delete: the C++ sources listed in Step 1
- Test: `cargo test --manifest-path rust/Cargo.toml --workspace --release`

**Interfaces:**
- Consumes: a green workspace test run from Task 1
- Produces: a tree whose solver code is only under `rust/`

- [ ] **Step 1: Delete the C++ solver trees and keep the reports**

Run:

```bash
git rm -r serial/src serial/tests
git rm -r omp/src omp/tests omp/CMakeLists.txt omp/build
git rm -r mpi/src mpi/matFact.cpp mpi/tests mpi/CMakeLists.txt
git rm -r mpi-hybrid/src mpi-hybrid/matFact.cpp mpi-hybrid/tests mpi-hybrid/CMakeLists.txt
```

If `serial/CMakeLists.txt` or `omp/src/CMakeLists.txt` remains, `git rm` that file too. Do not `git rm` anything under `report/`, `instances/`, `compare/`, or `openspec/`.

- [ ] **Step 2: Re-run the Rust tests**

Run: `cargo test --manifest-path rust/Cargo.toml --workspace --release -- --nocapture`

Expected: PASS. The tests read `instances/` and do not compile the deleted C++.

- [ ] **Step 3: Commit**

```bash
git add -A serial omp mpi mpi-hybrid
git commit -m "refactor: remove the C++ solvers after the Rust ports match"
```
