# Rust rewrite implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add four Rust matrix-factorisation solvers beside the C++ ones, with Rust tests and plots, and a same-host comparison of Rust and C++ wall-clock time.

**Architecture:** A dependency-free `mf-core` crate holds the parser, the glibc `random()` generator, the serial gradient step, and (from the MPI plan onward) the pure grid helpers. Four binary crates implement serial execution, a static thread split, pure MPI, and MPI plus threads. Each binary is tested on its own against the shared instance files. The design is `docs/superpowers/specs/2026-11-29-rust-rewrite-design.md`.

**Tech Stack:** Rust edition 2021, rustc 1.78 or newer, `mpi` crate 0.8.2, system OpenMPI, `std::thread`.

## Global Constraints

- Recommendations match `instances/<name>.out` byte for byte, including the final newline. Parallelism changes time and memory only.
- Ties keep the lowest item index. A user with no prediction above 0 gets item 0.
- Factor initialisation is `srandom(1)` in one defined order. Distributed ranks draw every value and store only their slice.
- A missing, unreadable, or inconsistent instance exits non-zero with a diagnostic on stderr. Every MPI rank terminates.
- The pure MPI binary does not read a thread-count variable and does not link a threading runtime.
- The hybrid binary requests `MPI_THREAD_FUNNELED`, runs MPI calls on the main thread, and defaults to one thread per rank.
- No MPI rank holds a dense copy of the full prediction matrix.
- Do not delete C++ sources, CMake tests, C++ CI jobs, course reports, or the committed macOS plots.
- C++ lives under `cpp/serial`, `cpp/omp`, `cpp/mpi`, and `cpp/mpi-hybrid`. Rust lives under `rust/`. `instances/` stays at the repository root.
- A test that checks recommendations reads `instances/<name>.in` and the sibling `instances/<name>.out`. It does not paste the instance text and it does not hardcode the item vector.
- Do not modify the moved macOS files `cpp/compare/data/comparison.{serial,omp,mpi,hybrid}.csv`, `cpp/compare/data/benchmark-config.json`, or `cpp/compare/plots/{time,speedup}.{bar,line}.png`.
- `cpp/compare` measures C++. `rust/compare` measures Rust. The repository-root `compare/` directory is the only place that compares the two, and only from one same-host run. `rustOverCpp` is Rust seconds divided by C++ seconds.

## Why this is five plans

The rewrite produces four solvers that can be tested independently, plus a measurement plan that leaves the C++ tree in place. One plan would force a reviewer to accept the MPI decomposition and the serial parser in the same pass. The plans are ordered because later crates link `mf-core`.

| Order | Plan | Delivers | Depends on |
|---|---|---|---|
| 1 | `2026-11-29-rust-core-serial.md` | C++ trees under `cpp/`; `mf-serial` matches every `.out` by reading those files | nothing |
| 2 | `2026-11-29-rust-threads.md` | `mf-threads` matches every `.out` at 1, 2, and 4 threads | plan 1 |
| 3 | `2026-11-29-rust-mpi.md` | `mf-mpi` matches every `.out` at the C++ process counts | plan 1 |
| 4 | `2026-11-29-rust-hybrid.md` | `mf-hybrid` matches every `.out`, and one thread matches `mf-mpi` | plans 2 and 3 |
| 5 | `2026-11-29-rust-cutover.md` | `rust/compare`, root `compare/` ratio, Rust CI; C++ stays | plans 1–4 |

Plans 2 and 3 can proceed in either order after plan 1. Plan 4 needs both.

## Spec coverage

| Requirement | Plan |
|---|---|
| Recommendation output matches `instances/*.out` | 1 (serial), 2, 3, 4 |
| Output invariant to process count, grid shape, empty blocks, thread count, repeated runs | 3 and 4 |
| Ties resolve to the lowest item index, including across process boundaries | 1 (unit test), 3 (row all-gather) |
| No positive prediction yields item 0 | 1 |
| Initialisation deterministic and independent of parallelism | 1 (generator), 3 (slice init) |
| Malformed instances fail without hanging | 1 (parser), 3 and 4 (abort every rank) |
| Per-rank memory falls as processes are added; bound documented | 3 |
| Each variant builds and tests from its own package | 1–4 |
| Pure MPI has no thread runtime | 3 (`Cargo.toml` has no thread crate; binary ignores `OMP_NUM_THREADS`) |
| Hybrid threads default to 1 and MPI stays on one thread | 4 |
| Variants agree on the reference files, not on each other | 1–4 |
| C++ build, tests, and macOS plots stay | 5 |
| Rust build and tests in CI | 5 |
| Rust speedup plots and a same-host Rust-versus-C++ comparison, with provenance | 5 |

## File map

Created by plan 1:

- `cpp/serial/`, `cpp/omp/`, `cpp/mpi/`, `cpp/mpi-hybrid/`, `cpp/compare/` (moved)
- `rust/Cargo.toml`, `rust/rust-toolchain.toml`
- `rust/mf-core/Cargo.toml`, `rust/mf-core/src/{lib,posix_random,instance,factors,recommend}.rs`
- `rust/mf-serial/Cargo.toml`, `rust/mf-serial/src/main.rs`, `rust/mf-serial/tests/instances.rs`, `rust/mf-serial/README.md`

Created by plan 2:

- `rust/mf-threads/Cargo.toml`, `rust/mf-threads/src/{lib,main,step}.rs`, `rust/mf-threads/tests/instances.rs`, `rust/mf-threads/README.md`

Created by plan 3:

- `rust/mf-core/src/grid.rs` (pure helpers added to the existing crate)
- `rust/mf-mpi/Cargo.toml`, `rust/mf-mpi/src/main.rs`, `rust/mf-mpi/tests/instances.rs`, `rust/mf-mpi/README.md`

Created by plan 4:

- `rust/mf-hybrid/Cargo.toml`, `rust/mf-hybrid/src/main.rs`, `rust/mf-hybrid/tests/instances.rs`, `rust/mf-hybrid/README.md`

Created by plan 5:

- `rust/compare/scripts/benchmark.py`, `rust/compare/scripts/graphs.R`
- `compare/scripts/measure_same_host.py`, `compare/scripts/test_measure_same_host.py`
- `compare/scripts/graphs_compare.R`
- `.github/workflows/benchmark-same-host.yml`
- `rust/compare/data/**`, `rust/compare/plots/**`, `compare/data/cpp/**`, `compare/data/paired.csv`, `compare/plots/time.{bar,line}.png`, `compare/plots/speedup.{bar,line}.png` (produced by the measurement task)

Modified by plan 5:

- `.github/workflows/tests.yml` (a Rust job is added; the C++ job stays)
- `README.md`, `cpp/compare/scripts/benchmark.py`, `cpp/compare/scripts/graphs.R`
- `openspec/specs/solver-variants/spec.md`

`.github/workflows/benchmark.yml` still regenerates only the C++ dataset, from `cpp/compare`.

The executable steps, with the test source and the implementation source, are in the five plan files named above. This file is the index and the coverage map. Do not implement from this file alone.
