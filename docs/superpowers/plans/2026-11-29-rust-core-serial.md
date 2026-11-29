# Serial Rust solver implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship `rust/mf-serial`, a single-threaded Rust solver whose stdout matches every `instances/*.out` file.

**Architecture:** `mf-core` owns the glibc TYPE_3 generator, the instance parser, the direct in-place gradient loop from `cpp/serial/src/updateLR.cpp`, and the strict-`>` argmax from `cpp/serial/src/filterFinalMatrix.cpp`. `mf-serial` is a binary that calls those functions in order. Later plans add crates; this plan does not. Task 0 moves the C++ trees under `cpp/` before any Rust crate is added.

**Tech Stack:** Rust edition 2021, no third-party crates.

## Global Constraints

- Recommendations match `instances/<name>.out` byte for byte, including the final newline.
- Ties keep the lowest item index. A user with no prediction above 0 gets item 0.
- Factor initialisation is `srandom(1)` then `L` in row-major user-feature order, then `R` in row-major feature-item order. Each draw is `random() as f64 / 2147483647.0 / features as f64`.
- The serial gradient loop adds each term directly onto `L` and `R`. It does not accumulate into a zeroed buffer and add once. That second form is the MPI association and belongs to a later plan.
- A bad instance prints `readInput: <message>` to stderr and exits 1. Stdout stays empty.
- A missing argument prints `usage: <argv0> <instance.in>` to stderr and exits 1.
- C++ sources live under `cpp/`. Rust sources live under `rust/`. `instances/` stays at the repository root.
- A test that checks recommendations reads `instances/<name>.in` and `instances/<name>.out`.

---

### Task 0: Move the C++ solvers under cpp/

**Files:**
- Move: `serial/` to `cpp/serial/`, `omp/` to `cpp/omp/`, `mpi/` to `cpp/mpi/`, `mpi-hybrid/` to `cpp/mpi-hybrid/`, `compare/` to `cpp/compare/`
- Modify: `cpp/serial/tests/CMakeLists.txt`, `cpp/serial/tests/instances.cpp`
- Modify: `cpp/omp/tests/CMakeLists.txt`, `cpp/omp/tests/instances.cpp`
- Modify: `cpp/mpi/tests/CMakeLists.txt`, `cpp/mpi-hybrid/tests/CMakeLists.txt`
- Modify: `cpp/compare/scripts/benchmark.py`, `cpp/compare/src/compare.cpp`
- Modify: `.github/workflows/tests.yml`, `.github/workflows/benchmark.yml`, `README.md`
- Test: `ctest` in each `cpp/<variant>/build`

**Interfaces:**
- Consumes: the four C++ trees at the repository root
- Produces: those trees under `cpp/`, including `cpp/compare` with the macOS CSVs and plots unchanged in content, serial and OpenMP tests reading `instances/<name>.in` and `instances/<name>.out` through `INSTANCES_DIR`, and the MPI drivers still passing those two paths at `../../../instances`

- [ ] **Step 1: Move the trees**

```bash
mkdir -p cpp
git mv serial omp mpi mpi-hybrid cpp/
git mv compare cpp/compare
```

- [ ] **Step 2: Point the serial and OpenMP tests at instances/**

In `cpp/serial/tests/CMakeLists.txt` and `cpp/omp/tests/CMakeLists.txt`, after `add_executable`, add:

```cmake
target_compile_definitions(${BINARY} PRIVATE "INSTANCES_DIR=\"${CMAKE_SOURCE_DIR}/../../instances\"")
```

In `cpp/serial/tests/instances.cpp` and `cpp/omp/tests/instances.cpp`, add this function above the tests:

```cpp
static std::string instancePath(const std::string &fileName, const char *extension) {
    return std::string(INSTANCES_DIR) + "/" + fileName + extension;
}
```

In each test, replace the `TECNICO` path block:

```cpp
    std::string instancesPath(std::getenv("TECNICO"));
    instancesPath += "/distributed_and_parallel_computing/instances/";
    std::string outputFileName = instancesPath + fileName + ".out";
    std::string inputFileName = instancesPath + fileName + ".in";
```

with:

```cpp
    std::string outputFileName = instancePath(fileName, ".out");
    std::string inputFileName = instancePath(fileName, ".in");
```

The rest of each test still reads `outputFileName` and passes `inputFileName` to `matFact`.

- [ ] **Step 3: Fix the MPI instance prefix**

In `cpp/mpi/tests/CMakeLists.txt` and `cpp/mpi-hybrid/tests/CMakeLists.txt`, replace

```cmake
set(INSTANCES_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../instances")
```

with

```cmake
set(INSTANCES_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../instances")
```

Those drivers already pass `${INSTANCES_DIR}/${inst}.in` and `${INSTANCES_DIR}/${inst}.out`.

- [ ] **Step 4: Point CI, the benchmark build, and the README at cpp/**

In `.github/workflows/tests.yml`, delete the step named `Point GoogleTest suites at instances/`. In the configure, build, and test steps, use `cpp/${{ matrix.project }}` wherever the workflow currently uses `${{ matrix.project }}` as a directory. The matrix values stay `serial`, `omp`, `mpi`, and `mpi-hybrid`.

In `.github/workflows/benchmark.yml`, replace the four compile lines with:

```yaml
          g++ -O3 -std=c++11 -fopenmp cpp/serial/src/*.cpp -o build/mf_serial
          g++ -O3 -std=c++11 -fopenmp cpp/omp/src/*.cpp    -o build/mf_omp
          mpicxx -O3 -std=c++11 cpp/mpi/matFact.cpp cpp/mpi/src/*.cpp -o build/mf_mpi
          mpicxx -O3 -std=c++11 -fopenmp cpp/mpi-hybrid/matFact.cpp cpp/mpi-hybrid/src/*.cpp \
            -o build/mf_mpi_hybrid
```

In `README.md`, use those same four source paths in the build block. Point the speedup image at `cpp/compare/plots/speedup.line.png`. Update the write-up links to `cpp/serial/report/main.pdf`, `cpp/omp/report/main.pdf`, `cpp/mpi/README.md`, `cpp/mpi/report/main.pdf`, `cpp/mpi-hybrid/README.md`, and `cpp/mpi-hybrid/report/main.pdf`.

In `cpp/compare/scripts/benchmark.py`, change the `ROOT` join from `"..", ".."` to `"..", "..", ".."`. Change the `OUTDIR` default to `os.path.join(os.path.dirname(__file__), "..", "data")`. Change the four default binary paths from `/tmp/mf_serial`, `/tmp/mf_omp`, `/tmp/mf_mpi`, and `/tmp/mf_mpi_hybrid` to `os.path.join(ROOT, "build", "mf_serial")`, `os.path.join(ROOT, "build", "mf_omp")`, `os.path.join(ROOT, "build", "mf_mpi")`, and `os.path.join(ROOT, "build", "mf_mpi_hybrid")`.

In `cpp/compare/src/compare.cpp`, replace each `"/compare/data/"` with `"/cpp/compare/data/"`.

In `.github/workflows/benchmark.yml`, run `python3 cpp/compare/scripts/benchmark.py` and `Rscript cpp/compare/scripts/graphs.R`, and `git add` the CSVs and plots under `cpp/compare/data` and `cpp/compare/plots` instead of `compare/data` and `compare/plots`.

- [ ] **Step 5: Build and test each C++ tree**

```bash
for project in serial omp; do
  cmake -S cpp/$project -B cpp/$project/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-pthread
  cmake --build cpp/$project/build --parallel
  ctest --test-dir cpp/$project/build --output-on-failure
done
for project in mpi mpi-hybrid; do
  cmake -S cpp/$project -B cpp/$project/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=mpicxx
  cmake --build cpp/$project/build --parallel
  ctest --test-dir cpp/$project/build --output-on-failure
done
```

Expected: each `ctest` passes. Serial and OpenMP pass without `TECNICO` set. The tests read `instances/*.in` and `instances/*.out`.

- [ ] **Step 6: Commit**

```bash
git add cpp .github/workflows/tests.yml .github/workflows/benchmark.yml README.md
git commit -m "refactor: move the C++ solvers under cpp"
```

---

### Task 1: Workspace and POSIX generator

**Files:**
- Create: `rust/Cargo.toml`
- Create: `rust/rust-toolchain.toml`
- Create: `rust/mf-core/Cargo.toml`
- Create: `rust/mf-core/src/lib.rs`
- Create: `rust/mf-core/src/posix_random.rs`
- Test: `rust/mf-core/src/posix_random.rs`

**Interfaces:**
- Consumes: nothing
- Produces: `mf_core::PosixRandom::seed(u32) -> PosixRandom`, `PosixRandom::next_u31(&mut self) -> u32`, `PosixRandom::next_f64(&mut self) -> f64` where `next_f64` is `next_u31() as f64 / 2147483647.0`

- [ ] **Step 1: Write the failing test**

Create `rust/mf-core/src/posix_random.rs` with only the test module and a stub type so the test file compiles far enough to fail the assertion. The first eight draws after `srandom(1)` were measured with `gcc` on this repository's machine.

```rust
#[derive(Debug)]
pub struct PosixRandom;

impl PosixRandom {
    pub fn seed(_seed: u32) -> Self {
        Self
    }

    pub fn next_u31(&mut self) -> u32 {
        0
    }

    pub fn next_f64(&mut self) -> f64 {
        self.next_u31() as f64 / 2147483647.0
    }
}

#[cfg(test)]
mod tests {
    use super::PosixRandom;

    #[test]
    fn srandom_1_matches_glibc_type3() {
        let mut rng = PosixRandom::seed(1);
        let draws: Vec<u32> = (0..8).map(|_| rng.next_u31()).collect();
        assert_eq!(
            draws,
            vec![
                1804289383, 846930886, 1681692777, 1714636915, 1957747793, 424238335,
                719885386, 1649760492,
            ]
        );
    }
}
```

Create `rust/mf-core/src/lib.rs`:

```rust
mod posix_random;

pub use posix_random::PosixRandom;
```

Create `rust/mf-core/Cargo.toml`:

```toml
[package]
name = "mf-core"
version = "0.1.0"
edition = "2021"
publish = false
```

Create `rust/Cargo.toml`:

```toml
[workspace]
resolver = "2"
members = ["mf-core"]

[profile.release]
opt-level = 3
lto = "thin"
codegen-units = 1
```

Create `rust/rust-toolchain.toml`:

```toml
[toolchain]
channel = "stable"
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test -p mf-core --manifest-path rust/Cargo.toml srandom_1 -- --nocapture`

Expected: FAIL because the eight draws are `0` rather than the glibc sequence.

- [ ] **Step 3: Write the generator**

Replace `rust/mf-core/src/posix_random.rs` with the TYPE_3 generator. Degree 31, separation 3, warm-up of `10 * 31` draws, the same linear congruential fill `srandom` uses (`16807 * lo - 2836 * hi`, modulus `2147483647`).

```rust
/// glibc TYPE_3 `random` / `srandom`. Degree 31, separation 3.
/// `next_f64` divides by `RAND_MAX` (`2147483647`), matching `RAND01` in
/// `cpp/serial/src/initialLR.cpp`.
#[derive(Debug)]
pub struct PosixRandom {
    state: [u32; 31],
    fptr: usize,
    rptr: usize,
}

impl PosixRandom {
    pub fn seed(seed: u32) -> Self {
        let seed = if seed == 0 { 1 } else { seed };
        let mut state = [0u32; 31];
        state[0] = seed;
        let mut word = seed as i32;
        for slot in state.iter_mut().skip(1) {
            let hi = word / 127773;
            let lo = word % 127773;
            word = 16807 * lo - 2836 * hi;
            if word < 0 {
                word += 2147483647;
            }
            *slot = word as u32;
        }
        let mut rng = Self {
            state,
            fptr: 3,
            rptr: 0,
        };
        for _ in 0..310 {
            rng.next_u31();
        }
        rng
    }

    pub fn next_u31(&mut self) -> u32 {
        let val = self.state[self.fptr].wrapping_add(self.state[self.rptr]);
        self.state[self.fptr] = val;
        let result = val >> 1;
        self.fptr += 1;
        if self.fptr >= 31 {
            self.fptr = 0;
            self.rptr += 1;
        } else {
            self.rptr += 1;
            if self.rptr >= 31 {
                self.rptr = 0;
            }
        }
        result
    }

    pub fn next_f64(&mut self) -> f64 {
        self.next_u31() as f64 / 2147483647.0
    }
}

#[cfg(test)]
mod tests {
    use super::PosixRandom;

    #[test]
    fn srandom_1_matches_glibc_type3() {
        let mut rng = PosixRandom::seed(1);
        let draws: Vec<u32> = (0..8).map(|_| rng.next_u31()).collect();
        assert_eq!(
            draws,
            vec![
                1804289383, 846930886, 1681692777, 1714636915, 1957747793, 424238335,
                719885386, 1649760492,
            ]
        );
    }

    #[test]
    fn seed_zero_matches_seed_one() {
        let mut zero = PosixRandom::seed(0);
        let mut one = PosixRandom::seed(1);
        assert_eq!(zero.next_u31(), one.next_u31());
    }
}
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `cargo test -p mf-core --manifest-path rust/Cargo.toml -- --nocapture`

Expected: both generator tests PASS.

- [ ] **Step 5: Commit**

Append `rust/target/` to `.gitignore` if that line is absent.

```bash
grep -qx 'rust/target/' .gitignore || printf '\nrust/target/\n' >> .gitignore
git add rust/Cargo.toml rust/rust-toolchain.toml rust/mf-core .gitignore
git commit -m "feat(rust): add a glibc TYPE_3 random generator"
```

---

### Task 2: Instance parser

**Files:**
- Create: `rust/mf-core/src/instance.rs`
- Modify: `rust/mf-core/src/lib.rs`
- Test: `rust/mf-core/src/instance.rs`

**Interfaces:**
- Consumes: nothing from Task 1
- Produces:
  - `mf_core::Instance { iterations: i32, convergence: f64, features: i32, users: i32, items: i32, user_index: Vec<i32>, item_index: Vec<i32>, value: Vec<f64> }`
  - `mf_core::InstanceError { message: String }`
  - `mf_core::parse_instance(&str) -> Result<Instance, InstanceError>`
  - `mf_core::load_instance(&str) -> Result<Instance, InstanceError>` where the argument is a filesystem path. Open failure uses the message `could not open '<path>'`.

Duplicate coordinates stay as separate entries. Every entry's `value` is the last raw value written for that coordinate, which is what `A[u, i]` holds in the serial update.

- [ ] **Step 1: Write the failing test**

Add the module to `rust/mf-core/src/lib.rs`:

```rust
mod instance;
mod posix_random;

pub use instance::{load_instance, parse_instance, Instance, InstanceError};
pub use posix_random::PosixRandom;
```

Create `rust/mf-core/src/instance.rs` containing this test module and temporary stubs that return an empty error so the assertions fail:

```rust
#[derive(Debug, Clone, PartialEq)]
pub struct InstanceError {
    pub message: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Instance {
    pub iterations: i32,
    pub convergence: f64,
    pub features: i32,
    pub users: i32,
    pub items: i32,
    pub user_index: Vec<i32>,
    pub item_index: Vec<i32>,
    pub value: Vec<f64>,
}

pub fn parse_instance(_text: &str) -> Result<Instance, InstanceError> {
    Err(InstanceError {
        message: "stub".to_string(),
    })
}

pub fn load_instance(path: &str) -> Result<Instance, InstanceError> {
    let text = std::fs::read_to_string(path).map_err(|_| InstanceError {
        message: format!("could not open '{path}'"),
    })?;
    parse_instance(&text)
}

#[cfg(test)]
mod tests {
    use super::{parse_instance, InstanceError};

    fn inst0_text() -> String {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../instances/inst0.in");
        std::fs::read_to_string(path).unwrap()
    }

    #[test]
    fn parses_inst0_header_and_entries() {
        let instance = parse_instance(&inst0_text()).unwrap();
        assert_eq!(instance.iterations, 5000);
        assert_eq!(instance.convergence, 0.001);
        assert_eq!(instance.features, 2);
        assert_eq!(instance.users, 3);
        assert_eq!(instance.items, 5);
        assert_eq!(instance.user_index, vec![0, 0, 1, 1, 2, 2, 2]);
        assert_eq!(instance.item_index, vec![0, 2, 2, 4, 1, 2, 3]);
        assert_eq!(instance.value, vec![2.0, 3.0, 3.0, 1.0, 5.0, 3.0, 4.0]);
    }

    #[test]
    fn duplicate_coordinate_keeps_both_entries_and_the_last_value() {
        let text = "\
1
0.5
1
1 1 2
0 0 1.0
0 0 5.0
";
        let instance = parse_instance(text).unwrap();
        assert_eq!(instance.user_index, vec![0, 0]);
        assert_eq!(instance.item_index, vec![0, 0]);
        assert_eq!(instance.value, vec![5.0, 5.0]);
    }

    #[test]
    fn rejects_a_short_file() {
        let err = parse_instance("1\n0.1\n").unwrap_err();
        assert_eq!(err.message, "file ended before the 4 header lines");
    }

    #[test]
    fn rejects_a_non_positive_dimension() {
        let text = "1\n0.1\n0\n1 1 0\n";
        let err = parse_instance(text).unwrap_err();
        assert_eq!(err.message, "number of features must be positive");
    }

    #[test]
    fn rejects_an_index_past_the_declared_size() {
        let text = "1\n0.1\n1\n1 1 1\n1 0 1.0\n";
        let err = parse_instance(text).unwrap_err();
        assert_eq!(err.message, "non-zero index out of range");
    }

    #[test]
    fn rejects_a_line_count_that_disagrees_with_the_header() {
        let text = "1\n0.1\n1\n1 1 1\n";
        let err = parse_instance(text).unwrap_err();
        assert_eq!(err.message, "expected 1 non-zero lines but found 0");
    }

    #[test]
    fn error_type_is_public() {
        let err = InstanceError {
            message: "could not open 'missing.in'".to_string(),
        };
        assert!(err.message.contains("missing.in"));
    }
}
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test -p mf-core --manifest-path rust/Cargo.toml parse -- --nocapture`

Expected: FAIL. `parses_inst0_header_and_entries` returns the stub error.

- [ ] **Step 3: Implement the parser**

Replace `parse_instance` in `rust/mf-core/src/instance.rs` with the following. Leave the structs, `load_instance`, and the tests in place. Add `use std::collections::HashMap;` at the top of the file, next to the other imports.

```rust
fn fail(message: impl Into<String>) -> InstanceError {
    InstanceError {
        message: message.into(),
    }
}

pub fn parse_instance(text: &str) -> Result<Instance, InstanceError> {
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() < 4 {
        return Err(fail("file ended before the 4 header lines"));
    }
    let iterations: i32 = lines[0]
        .trim()
        .parse()
        .map_err(|err| fail(format!("malformed instance file ({err})")))?;
    if iterations < 0 {
        return Err(fail("number of iterations must be non-negative"));
    }
    let convergence: f64 = lines[1]
        .trim()
        .parse()
        .map_err(|err| fail(format!("malformed instance file ({err})")))?;
    let features: i32 = lines[2]
        .trim()
        .parse()
        .map_err(|err| fail(format!("malformed instance file ({err})")))?;
    if features <= 0 {
        return Err(fail("number of features must be positive"));
    }
    let dims: Vec<&str> = lines[3].split_whitespace().collect();
    if dims.len() < 3 {
        return Err(fail("dimensions line needs 3 values"));
    }
    let users: i32 = dims[0]
        .parse()
        .map_err(|err| fail(format!("malformed instance file ({err})")))?;
    let items: i32 = dims[1]
        .parse()
        .map_err(|err| fail(format!("malformed instance file ({err})")))?;
    let nnz: i32 = dims[2]
        .parse()
        .map_err(|err| fail(format!("malformed instance file ({err})")))?;
    if users <= 0 || items <= 0 || nnz < 0 {
        return Err(fail("dimensions must be positive"));
    }
    let entries = &lines[4..];
    if entries.len() != nnz as usize {
        return Err(fail(format!(
            "expected {nnz} non-zero lines but found {}",
            entries.len()
        )));
    }

    let mut raw_user = Vec::with_capacity(entries.len());
    let mut raw_item = Vec::with_capacity(entries.len());
    let mut raw_value = Vec::with_capacity(entries.len());
    for line in entries {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 3 {
            return Err(fail("non-zero line needs 3 values"));
        }
        let user: i32 = cols[0]
            .parse()
            .map_err(|err| fail(format!("malformed instance file ({err})")))?;
        let item: i32 = cols[1]
            .parse()
            .map_err(|err| fail(format!("malformed instance file ({err})")))?;
        let value: f64 = cols[2]
            .parse()
            .map_err(|err| fail(format!("malformed instance file ({err})")))?;
        if user < 0 || user >= users || item < 0 || item >= items {
            return Err(fail("non-zero index out of range"));
        }
        raw_user.push(user);
        raw_item.push(item);
        raw_value.push(value);
    }

    let mut last = HashMap::<(i32, i32), f64>::new();
    for index in 0..raw_user.len() {
        last.insert((raw_user[index], raw_item[index]), raw_value[index]);
    }
    let value = (0..raw_user.len())
        .map(|index| last[&(raw_user[index], raw_item[index])])
        .collect();

    Ok(Instance {
        iterations,
        convergence,
        features,
        users,
        items,
        user_index: raw_user,
        item_index: raw_item,
        value,
    })
}
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `cargo test -p mf-core --manifest-path rust/Cargo.toml -- --nocapture`

Expected: generator tests and parser tests PASS.

- [ ] **Step 5: Commit**

```bash
git add rust/mf-core/src/instance.rs rust/mf-core/src/lib.rs
git commit -m "feat(rust): parse matrix-factorisation instance files"
```

---

### Task 3: Factor initialisation and the serial gradient step

**Files:**
- Create: `rust/mf-core/src/factors.rs`
- Modify: `rust/mf-core/src/lib.rs`
- Test: `rust/mf-core/src/factors.rs`

**Interfaces:**
- Consumes: `PosixRandom`, `Instance` from Tasks 1 and 2
- Produces:
  - `mf_core::Factors { l: Vec<f64>, r: Vec<f64> }` with `l.len() == users * features` and `r.len() == features * items`
  - `mf_core::initial_factors(users: i32, items: i32, features: i32) -> Factors`
  - `mf_core::gradient_step(instance: &Instance, factors: &mut Factors)`

`L` index is `user * features + feature`. `R` index is `feature * items + item`.

- [ ] **Step 1: Write the failing test**

Add `mod factors;` and `pub use factors::{gradient_step, initial_factors, Factors};` to `rust/mf-core/src/lib.rs`.

Create `rust/mf-core/src/factors.rs`:

```rust
use crate::{Instance, PosixRandom};

#[derive(Debug, Clone, PartialEq)]
pub struct Factors {
    pub l: Vec<f64>,
    pub r: Vec<f64>,
}

pub fn initial_factors(users: i32, items: i32, features: i32) -> Factors {
    let _ = (users, items, features, PosixRandom::seed(1));
    Factors {
        l: Vec::new(),
        r: Vec::new(),
    }
}

pub fn gradient_step(_instance: &Instance, _factors: &mut Factors) {}

#[cfg(test)]
mod tests {
    use super::{gradient_step, initial_factors};
    use crate::parse_instance;

    #[test]
    fn first_six_l_entries_for_three_users_and_two_features() {
        let factors = initial_factors(3, 5, 2);
        let scale = 2.0;
        let expected = [
            1804289383.0_f64 / 2147483647.0 / scale,
            846930886.0 / 2147483647.0 / scale,
            1681692777.0 / 2147483647.0 / scale,
            1714636915.0 / 2147483647.0 / scale,
            1957747793.0 / 2147483647.0 / scale,
            424238335.0 / 2147483647.0 / scale,
        ];
        assert_eq!(factors.l.len(), 6);
        assert_eq!(factors.r.len(), 10);
        for (got, want) in factors.l.iter().zip(expected) {
            assert_eq!(*got, want);
        }
    }

    #[test]
    fn one_step_matches_the_direct_serial_update() {
        let instance = parse_instance(
            "\
1
0.5
1
1 1 1
0 0 1.0
",
        )
        .unwrap();
        let mut factors = initial_factors(1, 1, 1);
        let l0 = factors.l[0];
        let r0 = factors.r[0];
        gradient_step(&instance, &mut factors);
        let delta = 1.0 - l0 * r0;
        assert_eq!(factors.l[0], l0 + 0.5 * (2.0 * delta * r0));
        assert_eq!(factors.r[0], r0 + 0.5 * (2.0 * delta * l0));
    }
}
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test -p mf-core --manifest-path rust/Cargo.toml --lib factors -- --nocapture`

Expected: FAIL. `factors.l.len()` is 0, and the one-step assertion does not hold.

- [ ] **Step 3: Implement init and the direct update**

Replace the two functions in `rust/mf-core/src/factors.rs`:

```rust
pub fn initial_factors(users: i32, items: i32, features: i32) -> Factors {
    let mut rng = PosixRandom::seed(1);
    let scale = f64::from(features);
    let l_len = users as usize * features as usize;
    let r_len = features as usize * items as usize;
    let mut l = Vec::with_capacity(l_len);
    let mut r = Vec::with_capacity(r_len);
    for _ in 0..l_len {
        l.push(rng.next_f64() / scale);
    }
    for _ in 0..r_len {
        r.push(rng.next_f64() / scale);
    }
    Factors { l, r }
}

pub fn gradient_step(instance: &Instance, factors: &mut Factors) {
    let features = instance.features as usize;
    let items = instance.items as usize;
    let alpha = instance.convergence;
    let nnz = instance.user_index.len();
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
    let store_l = factors.l.clone();
    let store_r = factors.r.clone();
    for index in 0..nnz {
        let user = instance.user_index[index] as usize;
        let item = instance.item_index[index] as usize;
        for feature in 0..features {
            factors.l[user * features + feature] +=
                alpha * (2.0 * delta[index] * store_r[feature * items + item]);
            factors.r[feature * items + item] +=
                alpha * (2.0 * delta[index] * store_l[user * features + feature]);
        }
    }
}
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `cargo test -p mf-core --manifest-path rust/Cargo.toml -- --nocapture`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add rust/mf-core/src/factors.rs rust/mf-core/src/lib.rs
git commit -m "feat(rust): initialise factors and run one serial gradient step"
```

---

### Task 4: Recommendation

**Files:**
- Create: `rust/mf-core/src/recommend.rs`
- Modify: `rust/mf-core/src/lib.rs`
- Test: `rust/mf-core/src/recommend.rs`

**Interfaces:**
- Consumes: `Instance`, `Factors`
- Produces:
  - `mf_core::recommend(instance: &Instance, factors: &Factors) -> Vec<i32>` with one entry per user
  - `mf_core::format_recommendations(items: &[i32]) -> String`, one decimal integer per line, including a newline after the last line

The prediction row for user `u` is accumulated as in `cpp/serial/src/computeB.cpp`: for each feature `k`, add `L[u, k] * R[k, item]` across items. Observed coordinates are then set to 0. The scan uses `max = 0`, `arg = 0`, and replaces them only when the prediction is strictly greater.

- [ ] **Step 1: Write the failing test**

Add `mod recommend;` and `pub use recommend::{format_recommendations, recommend};` to `lib.rs`.

Create `rust/mf-core/src/recommend.rs`:

```rust
use crate::{Factors, Instance};

pub fn recommend(_instance: &Instance, _factors: &Factors) -> Vec<i32> {
    Vec::new()
}

pub fn format_recommendations(items: &[i32]) -> String {
    let _ = items;
    String::new()
}

#[cfg(test)]
mod tests {
    use super::{format_recommendations, recommend};
    use crate::{parse_instance, Factors};

    #[test]
    fn tie_keeps_the_lower_item_and_a_non_positive_row_is_zero() {
        let instance = parse_instance(
            "\
0
0.1
1
2 3 1
0 0 9.0
",
        )
        .unwrap();
        // User 0: item 0 is masked, items 1 and 2 predict 1.0, so the lower index wins.
        // User 1: every prediction is 0, so the recommendation is item 0.
        let factors = Factors {
            l: vec![1.0, 0.0],
            r: vec![4.0, 1.0, 1.0],
        };
        assert_eq!(recommend(&instance, &factors), vec![1, 0]);
    }

    #[test]
    fn format_writes_one_integer_per_line() {
        assert_eq!(format_recommendations(&[1, 1, 0]), "1\n1\n0\n");
    }
}
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test -p mf-core --manifest-path rust/Cargo.toml recommend -- --nocapture`

Expected: FAIL. `recommend` returns an empty vector.

- [ ] **Step 3: Implement the argmax**

Replace the two functions:

```rust
pub fn recommend(instance: &Instance, factors: &Factors) -> Vec<i32> {
    let users = instance.users as usize;
    let items = instance.items as usize;
    let features = instance.features as usize;
    let mut masked = vec![Vec::<i32>::new(); users];
    for index in 0..instance.user_index.len() {
        masked[instance.user_index[index] as usize].push(instance.item_index[index]);
    }
    let mut recommendations = Vec::with_capacity(users);
    for user in 0..users {
        let mut row = vec![0.0; items];
        for feature in 0..features {
            let lik = factors.l[user * features + feature];
            for item in 0..items {
                row[item] += lik * factors.r[feature * items + item];
            }
        }
        for item in &masked[user] {
            row[*item as usize] = 0.0;
        }
        let mut max = 0.0;
        let mut arg = 0i32;
        for (item, prediction) in row.iter().enumerate() {
            if *prediction > max {
                max = *prediction;
                arg = item as i32;
            }
        }
        recommendations.push(arg);
    }
    recommendations
}

pub fn format_recommendations(items: &[i32]) -> String {
    let mut out = String::new();
    for item in items {
        out.push_str(&item.to_string());
        out.push('\n');
    }
    out
}
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `cargo test -p mf-core --manifest-path rust/Cargo.toml -- --nocapture`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add rust/mf-core/src/recommend.rs rust/mf-core/src/lib.rs
git commit -m "feat(rust): recommend the lowest item index on a tie"
```

---

### Task 5: Serial binary and instance oracle

**Files:**
- Create: `rust/mf-serial/Cargo.toml`
- Create: `rust/mf-serial/src/main.rs`
- Create: `rust/mf-serial/tests/instances.rs`
- Create: `rust/mf-serial/README.md`
- Modify: `rust/Cargo.toml` members list, append `"mf-serial"`
- Test: `rust/mf-serial/tests/instances.rs`

**Interfaces:**
- Consumes: `load_instance`, `initial_factors`, `gradient_step`, `recommend`, `format_recommendations`
- Produces: binary `mf-serial` that reads one path argument, runs `iterations` gradient steps, and prints the recommendations

- [ ] **Step 1: Write the failing test**

Create `rust/mf-serial/Cargo.toml`:

```toml
[package]
name = "mf-serial"
version = "0.1.0"
edition = "2021"
publish = false

[[bin]]
name = "mf-serial"
path = "src/main.rs"

[dependencies]
mf-core = { path = "../mf-core" }
```

Create `rust/mf-serial/src/main.rs` as an empty `fn main() {}` so the binary exists and the test can launch it.

Create `rust/mf-serial/tests/instances.rs`:

```rust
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
        assert_eq!(
            String::from_utf8(output.stdout).unwrap(),
            expected,
            "mismatch for {}",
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
```

Append the member in `rust/Cargo.toml`:

```toml
members = ["mf-core", "mf-serial"]
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test -p mf-serial --manifest-path rust/Cargo.toml -- --nocapture`

Expected: FAIL. `every_instance_matches_its_out_file` sees an empty stdout. The missing-argument test fails because stderr is empty.

- [ ] **Step 3: Implement the binary and the README**

Replace `rust/mf-serial/src/main.rs`:

```rust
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
```

Create `rust/mf-serial/README.md`:

```markdown
# mf-serial

Single-threaded matrix factorisation. This is the baseline the other solvers are compared with.

Build and run from the repository root:

```sh
cargo build --release --manifest-path rust/Cargo.toml -p mf-serial
./rust/target/release/mf-serial instances/inst0.in
```

The program prints one item index per user. `instances/inst0.out` is the reference. Thread-count variables are not read. The gradient update is the direct loop in `mf-core`: each observed entry adds its term onto `L` and `R` in file order.
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `cargo test -p mf-serial --manifest-path rust/Cargo.toml --release -- --nocapture`

Expected: PASS, including all seven committed instances (`inst0`, `inst1`, `inst2`, `inst30-40-10-2-10`, `inst500-500-20-2-100`, `inst1000-1000-100-2-30`, `inst200-10000-50-100-300`). `inst0` runs 5000 iterations on a 3 by 5 matrix; a release build keeps that under a second.

Also run the library tests once more:

Run: `cargo test -p mf-core --manifest-path rust/Cargo.toml -- --nocapture`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add rust/Cargo.toml rust/mf-serial
git commit -m "feat(rust): add the serial solver and check it against instances"
```
