# Rust rewrite of the matrix-factorisation recommenders

## Goal

Add four Rust programs beside the C++ solvers. The Rust programs keep the observable contract in `openspec/specs/`: the same instance files, the same recommendation text as `instances/*.out`, and the same four parallelism models (serial, shared-memory threads, pure MPI, MPI plus threads). The C++ sources, C++ tests, and the committed C++ plots stay.

## Current behaviour that the rewrite preserves

An instance file is four header lines and then one observed entry per line:

```
<iterations>
<convergence coefficient>
<features>
<users> <items> <non-zero count>
<user> <item> <value>
```

`cpp/serial/src/initialLR.cpp` seeds the POSIX `srandom(1)` generator and fills `L` (users by features, row-major) and then `R` (features by items, row-major). Each draw is `random() / RAND_MAX / features`. `RAND_MAX` is `2147483647`. The generator is glibc's TYPE_3 `random`: degree 31, separation 3, 310 discarded warm-up draws. A Python port of that generator matched `gcc`'s `random()` on this machine for the first eight draws after `srandom(1)`: `1804289383, 846930886, 1681692777, 1714636915, 1957747793, 424238335, 719885386, 1649760492`.

Each iteration computes the residual of every observed entry from the factors as they stood at the start of the iteration, then applies

```
L[u, k] += alpha * 2 * delta * R_old[k, i]
R[k, i] += alpha * 2 * delta * L_old[u, k]
```

The serial loop in `cpp/serial/src/updateLR.cpp` adds those terms directly onto `L` and `R`, in file order of the observed entries and in feature order inside each entry. The MPI loop in `cpp/mpi/src/updateLR.cpp` adds the same terms into zeroed partial gradients, sums `dL` across the row communicator and `dR` across the column communicator, then adds the reduced gradient once. Those two associations are not bit-identical. Both already match `instances/*.out`. The Rust serial path follows the direct loop. The Rust MPI path follows the partial-gradient loop.

The recommendation for a user is the item with the greatest predicted value among items that user did not rate. The scan starts at value `0` and index `0`, and it updates only on a strict `>`. A tie keeps the lower item index. A user whose unrated predictions are all `<= 0` gets item `0`.

The MPI grid is the one `MPI_Dims_create` returns for two dimensions (non-increasing factors: 8 processes is 4 by 2, 3 processes is 3 by 1). `MPI_Cart_create` is called with reorder disabled, so a rank's Cartesian coordinates are `row = rank / Pc`, `col = rank % Pc`. Block bounds are Quinn's formulas from `cpp/mpi/src/grid.h`:

```
block_low(id, p, n)    = (id * n) / p          // 64-bit intermediate
block_size(id, p, n)   = block_low(id+1) - block_low(id)
block_owner(idx, p, n) = (p * (idx + 1) - 1) / n
```

A non-zero `(u, i)` is owned by rank `block_owner(u) * Pc + block_owner(i)`. Inside that rank the entries stay in file order. Every rank draws the full `srandom(1)` sequence and stores only its own slice of `L` and `R`.

## Decisions

1. The Rust workspace lives in `rust/`. The C++ trees move, unchanged in behaviour, to `cpp/serial`, `cpp/omp`, `cpp/mpi`, and `cpp/mpi-hybrid`. Their tests, their CI job, and the committed macOS plots stay. `instances/` stays at the repository root. Every solver test reads an `instances/<name>.in` file and compares stdout with the sibling `instances/<name>.out` file.
2. Four binaries, four packages: `mf-serial`, `mf-threads`, `mf-mpi`, `mf-hybrid`. Each has its own tests and README. None depends on another variant's package.
3. Shared, non-variant code lives in `mf-core`: the parser, the POSIX generator, serial initialisation, the serial gradient step, the full-matrix argmax, and the pure grid helpers (block bounds, nonzero assignment, slice init, local argmax). The parallel gradient steps do not live in `mf-core`. A change to the MPI step cannot change the serial step.
4. `mf-threads` and the hybrid local step use `std::thread::scope` with a static contiguous split. Thread count comes from `OMP_NUM_THREADS` and defaults to 1 when the variable is unset, matching the hybrid C++ default. The pure MPI package does not read that variable and does not depend on a threading crate.
5. MPI uses the `mpi` crate 0.8.2 (rsmpi) with default features off, linked to the system MPI. `MPI_Dims_create` is the one direct FFI call. Argmax reduction along a grid row is an all-gather of `(value, global item index)` pairs followed by the same strict-`>` / lower-index rule, because rsmpi 0.8.2 has no safe `MPI_MAXLOC` binding. Column 0 sends its recommendations to world rank 0 with point-to-point messages. Reorder stays off, so the sender for grid row `r` is world rank `r * Pc`.
6. The parser accepts the same tokens as the serial C++ reader and applies the serial line-count rule to every variant: the number of entry lines must equal the declared count. A duplicate coordinate keeps every occurrence (each one contributes a gradient term) and uses the last value written for that coordinate as the residual target, which is what `A[u, i]` holds in `cpp/serial/src/updateLR.cpp`. The seven files in `instances/` have no duplicate coordinates and no extra entry lines. On those files the C++ MPI reader, which keeps each occurrence's own value and ignores trailing lines, sees the same entries.
7. No solver allocates a dense users-by-items prediction matrix except as a single user's row (serial and threads) or as the rank's own block `u_local * i_local` (MPI and hybrid). That block is the `U·I/P` term already documented in `cpp/mpi/README.md`.
8. Workspace edition is 2021. The minimum compiler is 1.78, which is the MSRV of `mpi` 0.8.2. Release builds use `opt-level = 3`, thin LTO, and one codegen unit.
9. C++ comparison lives in `cpp/compare/`: its scripts, the committed macOS CSVs, and the committed macOS plots. Rust comparison lives in `rust/compare/`: its scripts, its CSVs, and its speedup plots against Rust serial. The repository-root `compare/` directory compares the two languages. It runs both benchmarks in one invocation, writes a fresh C++ series to `compare/data/cpp/`, writes the Rust series to `rust/compare/data/`, and writes `compare/data/paired.csv` with `rustOverCpp` equal to Rust seconds divided by C++ seconds. `compare/scripts/graphs_compare.R` writes time and speedup charts for that pair into `compare/plots/`: `time.bar.png` and `time.line.png` plot C++ seconds and Rust seconds together, and `speedup.bar.png` and `speedup.line.png` plot C++ seconds divided by Rust seconds. A speedup above 1 means the Rust run finished in less time than the C++ run at the same instance, program, and core count. That run does not modify `cpp/compare/data` or `cpp/compare/plots`.
10. Course reports under `cpp/serial/report`, `cpp/omp/report`, `cpp/mpi/report`, and `cpp/mpi-hybrid/report` stay. They are the write-ups of the algorithm and the original C++ measurements. The root README keeps the C++ build and adds the Rust build and the same-host measurement command.

## Approaches considered

**Shared core and four binaries.** The parser, generator, tie-break, and block arithmetic are pure functions with table tests. Each variant owns only its gradient schedule and its `main`. Removing any one variant package leaves the others building. This is the chosen shape.

**Four copied trees and no shared crate.** This repeats the current C++ layout. The generator and the tie-break would exist four times, and a fix to one tree would be easy to miss in the others. The `.out` tests would still catch a wrong recommendation, but only after a full run.

**One binary with a mode flag.** One test suite would cover every mode only if the suite remembered to launch every mode. The solver-variants spec wants each deliverable to build and fail on its own. A single binary couples them.

## Layout

```
instances/                  shared .in and .out files, read by both test suites
cpp/
  serial/                     current serial tree, including its report
  omp/
  mpi/
  mpi-hybrid/
  compare/                    C++ benchmark scripts, macOS CSVs, macOS plots
rust/
  Cargo.toml                  workspace, release profile
  rust-toolchain.toml         channel = stable
  mf-core/
    src/lib.rs                re-exports
    src/posix_random.rs
    src/instance.rs
    src/factors.rs            full-matrix init and serial gradient step
    src/recommend.rs          full-matrix argmax
    src/grid.rs               block bounds, assignment, slice init, local argmax
  mf-serial/
    src/main.rs
    tests/instances.rs
    README.md
  mf-threads/
    src/lib.rs
    src/main.rs
    src/step.rs               static chunks, fold in chunk order
    tests/instances.rs
    README.md
  mf-mpi/
    src/main.rs               grid, scatter, gradient, gather, print
    README.md
    tests/instances.rs
  mf-hybrid/
    src/main.rs               the MPI driver plus the threaded local partial
    README.md
    tests/instances.rs
  compare/                    Rust scripts, CSVs, and speedup plots
compare/                      cpp versus rust from one same-host run
```

`mf-core/src/grid.rs` is added by the MPI plan, not by the serial plan. The serial plan does not need it. The MPI and hybrid drivers stay in one `main.rs` so the rsmpi communicator values stay in one function. Split a driver only if that file passes 400 lines, and move whole functions without changing them.

## Data flow

Serial and threads: one process loads the instance, draws the full factors, runs one gradient step per iteration, prints one item index per user.

MPI and hybrid: rank 0 loads and validates the file. It broadcasts a success flag before anything else. On failure every rank aborts. On success every rank receives the header. Rank 0 scatters the local non-zeros. Every rank draws the full factor sequence and keeps its slice. Each iteration accumulates a local partial gradient, all-reduces `dL` on the row communicator and `dR` on the column communicator, and adds the result. The final step builds the local prediction block, masks local observations, computes a local argmax with global item indexes, all-gathers those pairs along the row, and has column 0 send the winning indexes to rank 0. Rank 0 prints them in user order.

## Error handling

`load_instance` returns `InstanceError { message }`. The serial and thread binaries print `readInput: <message>` to stderr and exit 1. The MPI binaries print `mf-mpi: could not read a valid instance from '<path>'` (hybrid: `mf-hybrid`) from rank 0 and call `Communicator::abort(1)` on every rank. A missing argument prints a usage line and exits non-zero the same way. No path prints a recommendation after a failed read.

Validation rules, in order:

- The file must open.
- It must contain at least four lines.
- Line 1 is an integer iteration count, `>= 0`.
- Line 2 is a floating-point coefficient.
- Line 3 is an integer feature count, `> 0`.
- Line 4 has three tokens: users `> 0`, items `> 0`, non-zero count `>= 0`.
- The number of following lines equals the non-zero count.
- Each entry line has three tokens. The user and item indexes lie inside the declared dimensions.

Integer and float tokens follow Rust's `i32` and `f64` parsers, which accept an optional leading sign, matching the tokens the course files use. A token with trailing junk is rejected.

## Testing

Unit tests in `mf-core` lock the generator draws, the inst0 header, the duplicate-coordinate rule, the first `L` entries for a 3 by 2 factor, the block-owner example of 3 users on 4 ranks, and the argmax tie (equal values keep the lower index; nothing above 0 yields index 0).

Integration tests launch the binaries on every `instances/*.in` that has a sibling `.out`, read that `.out` file, and compare stdout byte for byte. A recommendation test does not paste an instance body and does not hardcode the item vector. The C++ serial and OpenMP suites stop using `$TECNICO` and read the same `instances/` directory through a path CMake passes in. The MPI CMake drivers keep passing `instances/<name>.in` and `instances/<name>.out`, with the relative prefix updated for `cpp/mpi/tests` and `cpp/mpi-hybrid/tests`. Thread tests repeat that at `OMP_NUM_THREADS` of 1, 2, and 4, and compare one thread against `mf-serial`. MPI tests repeat the C++ matrix: every instance at 1, 2, and 4 processes; shapes 3, 8, and 9 on `inst1000-1000-100-2-30`; 8 and 16 processes on `inst0` (empty blocks); two launches at 4 processes; missing argument, missing file, and a malformed file, each with a timeout. Hybrid tests require one thread to match `mf-mpi` at the same process count, and two threads to match the `.out` file, including the empty-block launch.

## Memory bound (MPI and hybrid)

For a `Pr` by `Pc` grid the rank holds:

| allocation | size |
|---|---|
| `L` and `dL` | `u_local * features` doubles, twice |
| `R` and `dR` | `features * i_local` doubles, twice |
| prediction block | `u_local * i_local` doubles |
| local non-zeros | three arrays of the cell's count |

`u_local` is about `users / Pr` and `i_local` is about `items / Pc`. The prediction block is the large term on the committed instances. The hybrid step adds one private `dL` and `dR` per extra thread, each the size of the local factors. Rank 0 holds the full non-zero list only while it builds the scatter buffers, then drops it before the iteration loop.

## Beside the C++ solvers

After all four binaries match the instance files, CI gains a Rust job and keeps the C++ matrix. `cpp/compare/` is the moved C++ benchmark. `rust/compare/` is the Rust benchmark. `compare/scripts/measure_same_host.py` runs `cpp/compare/scripts/benchmark.py` with `OUT_DIR=compare/data/cpp` and `rust/compare/scripts/benchmark.py` with `OUT_DIR=rust/compare/data`, then writes `compare/data/paired.csv`. It does not change either script's default output directory.

The same-host run uses each benchmark script's instance list, three repetitions reduced to the minimum, worker counts capped at the machine's core count, and two threads per rank for hybrid. Both sides are checked against `instances/*.out`. A non-zero mismatch fails the run. `rust/compare/scripts/graphs.R` writes the Rust speedup plots into `rust/compare/plots/`. `compare/scripts/graphs_compare.R` draws the time charts and the Rust-versus-C++ speedup charts from `paired.csv` into `compare/plots/`.

No plan deletes a C++ source, a CMake test, a course report, or a committed macOS plot.

## Plans

Implementation is split so each plan produces a runnable solver:

- `docs/superpowers/plans/2026-11-29-rust-core-serial.md`
- `docs/superpowers/plans/2026-11-29-rust-threads.md`
- `docs/superpowers/plans/2026-11-29-rust-mpi.md`
- `docs/superpowers/plans/2026-11-29-rust-hybrid.md`
- `docs/superpowers/plans/2026-11-29-rust-cutover.md`

`2026-11-29-rust-cutover.md` adds the Rust CI job, the same-host measurement, and the new plots. It does not remove the C++ solvers. The overview of how those plans fit together is `docs/superpowers/plans/2026-11-29-rust-rewrite.md`.
