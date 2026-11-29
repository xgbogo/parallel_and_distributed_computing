# Rust beside C++ implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Keep the C++ solvers, tests, and macOS plots, and add `rust/compare`, a repository-root `compare/` for C++ versus Rust, and a Rust CI job.

**Architecture:** `cpp/compare/scripts/benchmark.py` writes the C++ dataset to `cpp/compare/data` unless `OUT_DIR` is set. `rust/compare/scripts/benchmark.py` writes the Rust dataset to `rust/compare/data` unless `OUT_DIR` is set. `compare/scripts/measure_same_host.py` runs the C++ script into `compare/data/cpp` and the Rust script into `rust/compare/data`, then writes `compare/data/paired.csv`. Each `graphs.R` reads `../data` and writes `../plots` beside itself. `compare/scripts/graphs_compare.R` draws C++ and Rust times and the speedup of Rust versus C++. The design is `docs/superpowers/specs/2026-11-29-rust-rewrite-design.md`.

**Tech Stack:** Python 3, R with ggplot2, GitHub Actions, the existing `benchmark.py` timing loop.

## Global Constraints

- Do not delete C++ sources, CMake tests, C++ CI jobs, course reports, or the committed macOS plots.
- Do not modify `cpp/compare/data/comparison.serial.csv`, `cpp/compare/data/comparison.omp.csv`, `cpp/compare/data/comparison.mpi.csv`, `cpp/compare/data/comparison.hybrid.csv`, `cpp/compare/data/benchmark-config.json`, or `cpp/compare/plots/time.bar.png`, `cpp/compare/plots/time.line.png`, `cpp/compare/plots/speedup.bar.png`, `cpp/compare/plots/speedup.line.png`.
- `.github/workflows/benchmark.yml` keeps regenerating only the C++ dataset under `cpp/compare`. Its compile lines use `cpp/serial`, `cpp/omp`, `cpp/mpi`, and `cpp/mpi-hybrid`, which Task 0 of the serial plan already set.
- `rustOverCpp` is Rust seconds divided by C++ seconds, from one same-host run.
- The same-host measurement uses `benchmark.py` defaults: instances `inst1000-1000-100-2-30`, `inst500-500-20-2-100`, and `inst200-10000-50-100-300`; three repetitions reduced to the minimum; worker counts capped at the core count; two hybrid threads per rank.
- Both toolchains are checked against `instances/*.out`. A mismatch fails the measurement.

---

### Task 1: Same-host measurement script

**Files:**
- Modify: `cpp/compare/scripts/benchmark.py` (`write_config` only; `ROOT`, `OUTDIR`, and the binary defaults are already set by Task 0)
- Create: `rust/compare/scripts/benchmark.py`
- Create: `compare/scripts/measure_same_host.py`
- Test: `compare/scripts/test_measure_same_host.py`

**Interfaces:**
- Consumes: `benchmark.py`'s `OUT_DIR`, `SERIAL_BIN`, `OMP_BIN`, `MPI_BIN`, `HYBRID_BIN`, and CSV schema
- Produces:
  - `write_config` adds `toolchain` (`c++` by default, or `rust` when `TOOLCHAIN=rust`) and leaves the default variant strings unchanged
  - `pair_directories(cpp_dir, rust_dir, out_csv)` writes `paired.csv`
  - `main()` runs `cpp/compare/scripts/benchmark.py` into `compare/data/cpp` and `rust/compare/scripts/benchmark.py` into `rust/compare/data`, then writes `compare/data/paired.csv`

- [ ] **Step 1: Write the failing test**

Create `compare/scripts/test_measure_same_host.py`:

```python
import csv
import importlib.util
import json
import os
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    return load_path(os.path.join(HERE, name + ".py"))


def load_path(path):
    spec = importlib.util.spec_from_file_location("under_test_" + os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(path)))), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_program(directory, program, threads, loop):
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, "comparison.%s.csv" % program)
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "fileName", "numberOfThreads", "resultsAreCorrect",
            "readInput", "initialLR", "loop", "finalFiltering",
        ])
        writer.writerow(["../instances/inst0.in", threads, 0, 0, 0, loop, 0])


def write_side(directory, loops, threads, hybrid_threads):
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "benchmark-config.json"), "w") as handle:
        handle.write('{"hybridThreadsPerRank": %d}\n' % hybrid_threads)
    write_program(directory, "serial", threads["serial"], loops["serial"])
    write_program(directory, "omp", threads["omp"], loops["omp"])
    write_program(directory, "mpi", threads["mpi"], loops["mpi"])
    write_program(directory, "hybrid", threads["hybrid"], loops["hybrid"])


class MeasureSameHostTest(unittest.TestCase):
    def test_default_output_dirs_stay_beside_each_script(self):
        os.environ.pop("OUT_DIR", None)
        os.environ.pop("TOOLCHAIN", None)
        root = os.path.abspath(os.path.join(HERE, "..", ".."))
        cpp = load_path(os.path.join(root, "cpp", "compare", "scripts", "benchmark.py"))
        rust = load_path(os.path.join(root, "rust", "compare", "scripts", "benchmark.py"))
        self.assertEqual(cpp.OUTDIR, os.path.join(root, "cpp", "compare", "data"))
        self.assertEqual(rust.OUTDIR, os.path.join(root, "rust", "compare", "data"))
        rust_dir = tempfile.mkdtemp()
        old = rust.OUTDIR
        try:
            rust.OUTDIR = rust_dir
            rust.write_config(0)
            with open(os.path.join(rust_dir, "benchmark-config.json")) as handle:
                written = json.load(handle)
        finally:
            rust.OUTDIR = old
        self.assertEqual(written["toolchain"], "rust")
        self.assertEqual(written["variants"]["serial"], "Rust mf-serial, one thread")

    def test_toolchain_label_defaults_to_cpp_and_can_name_rust(self):
        root = os.path.abspath(os.path.join(HERE, "..", ".."))
        bench = load_path(os.path.join(root, "cpp", "compare", "scripts", "benchmark.py"))
        os.environ.pop("TOOLCHAIN", None)
        cpp_dir = tempfile.mkdtemp()
        rust_dir = tempfile.mkdtemp()
        old = bench.OUTDIR
        try:
            bench.OUTDIR = cpp_dir
            bench.write_config(0)
            with open(os.path.join(cpp_dir, "benchmark-config.json")) as handle:
                cpp = json.load(handle)
            os.environ["TOOLCHAIN"] = "rust"
            bench.OUTDIR = rust_dir
            bench.write_config(0)
            with open(os.path.join(rust_dir, "benchmark-config.json")) as handle:
                rust = json.load(handle)
        finally:
            os.environ.pop("TOOLCHAIN", None)
            bench.OUTDIR = old
        self.assertEqual(cpp["toolchain"], "c++")
        self.assertEqual(cpp["variants"]["omp"], "OpenMP, numberOfThreads is threads")
        self.assertEqual(rust["toolchain"], "rust")
        self.assertEqual(rust["variants"]["serial"], "Rust mf-serial, one thread")
        self.assertEqual(
            rust["variants"]["omp"],
            "Rust mf-threads, numberOfThreads is threads",
        )

    def test_pairs_rows_and_divides_rust_time_by_cpp_time(self):
        measure = load("measure_same_host")
        root = tempfile.mkdtemp()
        cpp = os.path.join(root, "cpp")
        rust = os.path.join(root, "rust")
        threads = {"serial": 1, "omp": 2, "mpi": 2, "hybrid": 1}
        write_side(cpp, {"serial": 2, "omp": 2, "mpi": 3, "hybrid": 4}, threads, 2)
        write_side(rust, {"serial": 4, "omp": 1, "mpi": 3, "hybrid": 2}, threads, 2)
        out = os.path.join(root, "paired.csv")
        measure.pair_directories(cpp, rust, out)
        with open(out, newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(rows, [
            {
                "fileName": "../instances/inst0.in",
                "program": "hybrid",
                "cores": "2",
                "cppSeconds": "4.0",
                "rustSeconds": "2.0",
                "rustOverCpp": "0.5",
                "cppMismatches": "0",
                "rustMismatches": "0",
            },
            {
                "fileName": "../instances/inst0.in",
                "program": "mpi",
                "cores": "2",
                "cppSeconds": "3.0",
                "rustSeconds": "3.0",
                "rustOverCpp": "1.0",
                "cppMismatches": "0",
                "rustMismatches": "0",
            },
            {
                "fileName": "../instances/inst0.in",
                "program": "omp",
                "cores": "2",
                "cppSeconds": "2.0",
                "rustSeconds": "1.0",
                "rustOverCpp": "0.5",
                "cppMismatches": "0",
                "rustMismatches": "0",
            },
            {
                "fileName": "../instances/inst0.in",
                "program": "serial",
                "cores": "1",
                "cppSeconds": "2.0",
                "rustSeconds": "4.0",
                "rustOverCpp": "2.0",
                "cppMismatches": "0",
                "rustMismatches": "0",
            },
        ])

    def test_unpaired_shapes_fail(self):
        measure = load("measure_same_host")
        root = tempfile.mkdtemp()
        cpp = os.path.join(root, "cpp")
        rust = os.path.join(root, "rust")
        write_side(
            cpp,
            {"serial": 2, "omp": 2, "mpi": 3, "hybrid": 4},
            {"serial": 1, "omp": 2, "mpi": 2, "hybrid": 1},
            2,
        )
        write_side(
            rust,
            {"serial": 2, "omp": 2, "mpi": 3, "hybrid": 4},
            {"serial": 1, "omp": 2, "mpi": 4, "hybrid": 1},
            2,
        )
        with self.assertRaises(SystemExit) as caught:
            measure.pair_directories(cpp, rust, os.path.join(root, "paired.csv"))
        self.assertIn("unpaired rows", str(caught.exception))

    def test_different_hybrid_thread_counts_fail(self):
        measure = load("measure_same_host")
        root = tempfile.mkdtemp()
        cpp = os.path.join(root, "cpp")
        rust = os.path.join(root, "rust")
        threads = {"serial": 1, "omp": 1, "mpi": 1, "hybrid": 1}
        loops = {"serial": 1, "omp": 1, "mpi": 1, "hybrid": 1}
        write_side(cpp, loops, threads, 2)
        write_side(rust, loops, threads, 1)
        with self.assertRaises(SystemExit) as caught:
            measure.pair_directories(cpp, rust, os.path.join(root, "paired.csv"))
        self.assertIn("hybrid thread counts differ: cpp 2 rust 1", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python3 compare/scripts/test_measure_same_host.py`

Expected: FAIL. `rust/compare/scripts/benchmark.py` does not exist yet, and `write_config` does not yet write `toolchain`.

- [ ] **Step 3: Record the toolchain and pair the two series**

In `cpp/compare/scripts/benchmark.py`, inside `write_config`, immediately before `cfg = {`, insert:

```python
    toolchain = env("TOOLCHAIN", "c++")
    if toolchain == "rust":
        variants = {
            "serial": "Rust mf-serial, one thread",
            "omp": "Rust mf-threads, numberOfThreads is threads",
            "mpi": "Rust mf-mpi, numberOfThreads is processes",
            "hybrid": "Rust mf-hybrid, numberOfThreads is processes at "
                      "%d thread(s) per rank" % HYBRID_THREADS,
        }
    else:
        variants = {
            "serial": "sequential baseline",
            "omp": "OpenMP, numberOfThreads is threads",
            "mpi": "pure MPI, numberOfThreads is processes",
            "hybrid": "MPI+OpenMP, numberOfThreads is processes at "
                      "%d thread(s) per rank" % HYBRID_THREADS,
        }
```

Replace the `"variants": { ... }` entry in `cfg` with:

```python
        "toolchain": toolchain,
        "variants": variants,
```

Leave each script's default `OUTDIR` as the `data` directory beside that script: `cpp/compare/data` and `rust/compare/data`.

Create `rust/compare/scripts/benchmark.py` by copying `cpp/compare/scripts/benchmark.py`. In the copy, change the `TOOLCHAIN` default from `"c++"` to `"rust"`, and change the four default binary paths to `os.path.join(ROOT, "rust", "target", "release", "mf-serial")`, `os.path.join(ROOT, "rust", "target", "release", "mf-threads")`, `os.path.join(ROOT, "rust", "target", "release", "mf-mpi")`, and `os.path.join(ROOT, "rust", "target", "release", "mf-hybrid")`. `ROOT` stays three directories above the script, and `OUTDIR` stays `os.path.join(os.path.dirname(__file__), "..", "data")`.

Create `compare/scripts/measure_same_host.py`:

```python
#!/usr/bin/env python3
import csv
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CPP_BENCH = os.path.join(ROOT, "cpp", "compare", "scripts", "benchmark.py")
RUST_BENCH = os.path.join(ROOT, "rust", "compare", "scripts", "benchmark.py")
CPP_OUT = os.path.join(ROOT, "compare", "data", "cpp")
RUST_OUT = os.path.join(ROOT, "rust", "compare", "data")
PAIRED = os.path.join(ROOT, "compare", "data", "paired.csv")
PROGRAMS = ("serial", "omp", "mpi", "hybrid")


def run_benchmark(script, out_dir, bins, toolchain):
    env = dict(os.environ)
    env["OUT_DIR"] = out_dir
    env["TOOLCHAIN"] = toolchain
    env.update(bins)
    subprocess.check_call([sys.executable, script], env=env, cwd=ROOT)


def total(row):
    return (
        float(row["readInput"])
        + float(row["initialLR"])
        + float(row["loop"])
        + float(row["finalFiltering"])
    )


def load(directory):
    rows = []
    for name in PROGRAMS:
        path = os.path.join(directory, "comparison.%s.csv" % name)
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle):
                row["program"] = name
                rows.append(row)
    return rows


def hybrid_threads(directory):
    path = os.path.join(directory, "benchmark-config.json")
    with open(path) as handle:
        text = handle.read()
    key = '"hybridThreadsPerRank"'
    start = text.find(key)
    if start < 0:
        raise SystemExit("missing hybridThreadsPerRank in %s" % path)
    digits = ""
    seen = False
    for ch in text[start + len(key):]:
        if ch.isdigit():
            digits += ch
            seen = True
        elif seen:
            break
    if not digits:
        raise SystemExit("missing hybridThreadsPerRank in %s" % path)
    return int(digits)


def cores(row, hybrid_thread_count):
    count = int(row["numberOfThreads"])
    if row["program"] == "hybrid":
        return count * hybrid_thread_count
    return count


def pair_directories(cpp_dir, rust_dir, out_csv):
    cpp_threads = hybrid_threads(cpp_dir)
    rust_threads = hybrid_threads(rust_dir)
    if cpp_threads != rust_threads:
        raise SystemExit(
            "hybrid thread counts differ: cpp %d rust %d" % (cpp_threads, rust_threads)
        )
    cpp_rows = {
        (row["fileName"], row["program"], cores(row, cpp_threads)): row
        for row in load(cpp_dir)
    }
    rust_rows = {
        (row["fileName"], row["program"], cores(row, rust_threads)): row
        for row in load(rust_dir)
    }
    only_cpp = sorted(set(cpp_rows) - set(rust_rows))
    only_rust = sorted(set(rust_rows) - set(cpp_rows))
    if only_cpp or only_rust:
        raise SystemExit(
            "unpaired rows cpp-only %s rust-only %s" % (only_cpp, only_rust)
        )
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "fileName", "program", "cores",
            "cppSeconds", "rustSeconds", "rustOverCpp",
            "cppMismatches", "rustMismatches",
        ])
        for key in sorted(cpp_rows):
            cpp = cpp_rows[key]
            rust = rust_rows[key]
            cpp_seconds = total(cpp)
            rust_seconds = total(rust)
            ratio = (rust_seconds / cpp_seconds) if cpp_seconds else ""
            writer.writerow([
                cpp["fileName"],
                cpp["program"],
                key[2],
                round(cpp_seconds, 4),
                round(rust_seconds, 4),
                round(ratio, 4) if ratio != "" else "",
                cpp["resultsAreCorrect"],
                rust["resultsAreCorrect"],
            ])


def main():
    cpp_bins = {
        "SERIAL_BIN": os.environ.get("CPP_SERIAL_BIN", os.path.join(ROOT, "build", "mf_serial")),
        "OMP_BIN": os.environ.get("CPP_OMP_BIN", os.path.join(ROOT, "build", "mf_omp")),
        "MPI_BIN": os.environ.get("CPP_MPI_BIN", os.path.join(ROOT, "build", "mf_mpi")),
        "HYBRID_BIN": os.environ.get("CPP_HYBRID_BIN", os.path.join(ROOT, "build", "mf_mpi_hybrid")),
    }
    rust_bins = {
        "SERIAL_BIN": os.environ.get(
            "RUST_SERIAL_BIN", os.path.join(ROOT, "rust", "target", "release", "mf-serial")
        ),
        "OMP_BIN": os.environ.get(
            "RUST_OMP_BIN", os.path.join(ROOT, "rust", "target", "release", "mf-threads")
        ),
        "MPI_BIN": os.environ.get(
            "RUST_MPI_BIN", os.path.join(ROOT, "rust", "target", "release", "mf-mpi")
        ),
        "HYBRID_BIN": os.environ.get(
            "RUST_HYBRID_BIN", os.path.join(ROOT, "rust", "target", "release", "mf-hybrid")
        ),
    }
    run_benchmark(CPP_BENCH, CPP_OUT, cpp_bins, "c++")
    run_benchmark(RUST_BENCH, RUST_OUT, rust_bins, "rust")
    pair_directories(CPP_OUT, RUST_OUT, PAIRED)
    print("wrote %s" % PAIRED)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `python3 compare/scripts/test_measure_same_host.py`

Expected: `OK` and 5 tests.

- [ ] **Step 5: Commit**

```bash
git add cpp/compare/scripts/benchmark.py rust/compare/scripts/benchmark.py compare/scripts/measure_same_host.py compare/scripts/test_measure_same_host.py
git commit -m "test: pair same-host C++ and Rust timings"
```

---

### Task 2: Rust plots and the comparison plots

**Files:**
- Modify: `cpp/compare/scripts/graphs.R` and `rust/compare/scripts/graphs.R` (the `dataDir` and `plotsDir` assignments only; create the Rust file by copying the C++ file first)
- Create: `compare/scripts/graphs_compare.R`
- Test: a fixture run of `graphs_compare.R` and a fixture run of `graphs.R`

**Interfaces:**
- Consumes: `paired.csv` columns from Task 1, and `comparison.*.csv` plus `benchmark-config.json` in a data directory
- Produces: `rust/compare/plots/{time,speedup}.{bar,line}.png` when `DATA_DIR` and `PLOTS_DIR` point at the Rust series, and `compare/plots/time.{bar,line}.png` plus `compare/plots/speedup.{bar,line}.png` from the default paired path. The comparison speedup is C++ seconds divided by Rust seconds.

- [ ] **Step 1: Write the plot scripts**

Copy `cpp/compare/scripts/graphs.R` to `rust/compare/scripts/graphs.R`. In both files, replace

```r
dataDir  <- normalizePath(file.path(scriptDir, "..", "data"))
plotsDir <- file.path(scriptDir, "..", "plots")
```

with

```r
dataDirEnv <- Sys.getenv("DATA_DIR", unset = "")
plotsDirEnv <- Sys.getenv("PLOTS_DIR", unset = "")
dataDir <- if (!nzchar(dataDirEnv)) normalizePath(file.path(scriptDir, "..", "data")) else normalizePath(dataDirEnv)
plotsDir <- if (!nzchar(plotsDirEnv)) file.path(scriptDir, "..", "plots") else plotsDirEnv
```

Create `compare/scripts/graphs_compare.R`:

```r
library("ggplot2")

args <- commandArgs(trailingOnly = FALSE)
fileArg <- sub("^--file=", "", args[grep("^--file=", args)])
scriptDir <- if (length(fileArg) > 0) dirname(normalizePath(fileArg)) else getwd()
pairedEnv <- Sys.getenv("PAIRED_CSV", unset = "")
plotsEnv <- Sys.getenv("PLOTS_DIR", unset = "")
pairedPath <- if (!nzchar(pairedEnv)) file.path(scriptDir, "..", "data", "paired.csv") else pairedEnv
plotsDir <- if (!nzchar(plotsEnv)) file.path(scriptDir, "..", "plots") else plotsEnv
dir.create(plotsDir, showWarnings = FALSE, recursive = TRUE)

df <- read.csv(pairedPath, header = TRUE, strip.white = TRUE)
df$fileName <- sub("\\.in$", "", basename(as.character(df$fileName)))
df$program <- factor(df$program, levels = c("serial", "omp", "mpi", "hybrid"))

long <- rbind(
  data.frame(fileName = df$fileName, program = df$program, cores = df$cores, language = "c++", seconds = df$cppSeconds),
  data.frame(fileName = df$fileName, program = df$program, cores = df$cores, language = "rust", seconds = df$rustSeconds)
)

savePlot <- function(p, file) {
  ggsave(file.path(plotsDir, file), p, width = 11, height = 4, dpi = 120)
}

df$speedup <- df$cppSeconds / df$rustSeconds
df$speedup[!is.finite(df$speedup)] <- NaN

savePlot(
  ggplot(long, aes(cores, seconds, fill = language, group = language)) +
    geom_bar(stat = "identity", position = position_dodge()) +
    labs(x = "Cores used", y = "Time (s)", title = "C++ and Rust wall-clock time") +
    facet_grid(program ~ fileName),
  "time.bar.png")

savePlot(
  ggplot(long, aes(cores, seconds, color = language, linetype = program, group = interaction(language, program))) +
    geom_line() + geom_point() +
    labs(x = "Cores used", y = "Time (s)", title = "C++ and Rust wall-clock time") +
    facet_grid(. ~ fileName),
  "time.line.png")

savePlot(
  ggplot(df, aes(cores, speedup, fill = program, group = program)) +
    geom_bar(stat = "identity", position = position_dodge()) +
    labs(x = "Cores used", y = "C++ time / Rust time", title = "Speedup of Rust versus C++") +
    facet_grid(. ~ fileName),
  "speedup.bar.png")

savePlot(
  ggplot(df, aes(cores, speedup, color = program, group = program)) +
    geom_line() + geom_point() +
    geom_hline(yintercept = 1, linetype = "dashed", color = "grey50") +
    labs(x = "Cores used", y = "C++ time / Rust time", title = "Speedup of Rust versus C++") +
    facet_grid(. ~ fileName),
  "speedup.line.png")

cat("Wrote plots to", normalizePath(plotsDir), "\n")
```

- [ ] **Step 2: Render a fixture and confirm the published plots are untouched**

Run from the repository root. `DATA_DIR` has to exist before `graphs.R` calls `normalizePath`.

```bash
tmp=$(mktemp -d)
mkdir -p "$tmp/rust-plots" "$tmp/compare-plots" "$tmp/rust-data"
header='fileName,numberOfThreads,resultsAreCorrect,numberOfUsers,numberOfItems,numberOfFeatures,numberOfNonZeroElements,numberOfIterations,readInput,initialLR,loop,finalFiltering,total'
for program in serial omp mpi hybrid; do
  printf '%s\n../instances/inst0.in,1,0,3,5,2,7,1,0,0,2,0,2\n' "$header" > "$tmp/rust-data/comparison.$program.csv"
done
printf '%s\n' '{"hybridThreadsPerRank": 2}' > "$tmp/rust-data/benchmark-config.json"
DATA_DIR="$tmp/rust-data" PLOTS_DIR="$tmp/rust-plots" Rscript rust/compare/scripts/graphs.R
test -s "$tmp/rust-plots/time.line.png"
test -s "$tmp/rust-plots/speedup.line.png"
cat > "$tmp/paired.csv" << 'EOF'
fileName,program,cores,cppSeconds,rustSeconds,rustOverCpp,cppMismatches,rustMismatches
../instances/inst0.in,serial,1,2.0,4.0,2.0,0,0
EOF
PAIRED_CSV="$tmp/paired.csv" PLOTS_DIR="$tmp/compare-plots" Rscript compare/scripts/graphs_compare.R
test -s "$tmp/compare-plots/time.bar.png"
test -s "$tmp/compare-plots/time.line.png"
test -s "$tmp/compare-plots/speedup.bar.png"
test -s "$tmp/compare-plots/speedup.line.png"
git diff --exit-code -- cpp/compare/data/comparison.serial.csv cpp/compare/data/comparison.omp.csv cpp/compare/data/comparison.mpi.csv cpp/compare/data/comparison.hybrid.csv cpp/compare/data/benchmark-config.json cpp/compare/plots/time.bar.png cpp/compare/plots/time.line.png cpp/compare/plots/speedup.bar.png cpp/compare/plots/speedup.line.png
```

Expected: both scripts print `Wrote plots to` the temp directory, the four checked PNG files are non-empty, and `git diff` exits 0. If `git diff` is not empty, `graphs.R` ignored `PLOTS_DIR` and rewrote the macOS plots: restore those paths with `git checkout --` and fix the assignment before continuing.

- [ ] **Step 3: Commit**

```bash
git add rust/compare/scripts/graphs.R cpp/compare/scripts/graphs.R compare/scripts/graphs_compare.R
git commit -m "test: plot Rust and C++ times and speedups"
```

---

### Task 3: Rust CI beside the C++ CI

**Files:**
- Modify: `.github/workflows/tests.yml` (append a job; do not change the `test` job)
- Create: `.github/workflows/benchmark-same-host.yml`
- Test: `python3 compare/scripts/test_measure_same_host.py` is the fast check this job runs before `cargo test`

**Interfaces:**
- Consumes: the four Rust binaries and the two plot scripts
- Produces: a `rust` job on the existing tests workflow, and a manual workflow that writes `compare/data/cpp/`, `compare/data/paired.csv`, `rust/compare/data/`, `rust/compare/plots/`, and `compare/plots/`

- [ ] **Step 1: Append the Rust test job**

Append this job to `.github/workflows/tests.yml` at the same indentation as `test:`. Leave the existing `test` job and its steps unchanged. That job already configures `cpp/${{ matrix.project }}` from Task 0 of the serial plan.

```yaml
  rust:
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

      - name: Pairing script
        run: python3 compare/scripts/test_measure_same_host.py

      - name: Test
        run: cargo test --manifest-path rust/Cargo.toml --workspace --release -- --nocapture
```

- [ ] **Step 2: Add the same-host benchmark workflow**

Create `.github/workflows/benchmark-same-host.yml`:

```yaml
name: benchmark-same-host

on:
  workflow_dispatch:
    inputs:
      commit:
        description: Commit the same-host CSVs and plots
        type: boolean
        default: false
      reps:
        description: Repetitions per measurement (minimum is kept)
        type: string
        default: "3"

permissions:
  contents: write

jobs:
  benchmark:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Install dependencies
        run: |
          sudo apt-get update
          sudo apt-get install -y --no-install-recommends \
            build-essential libopenmpi-dev openmpi-bin \
            libclang-dev pkg-config r-base-core r-cran-ggplot2

      - uses: dtolnay/rust-toolchain@stable

      - name: Build C++ and Rust solvers
        run: |
          mkdir -p build
          g++ -O3 -std=c++11 -fopenmp cpp/serial/src/*.cpp -o build/mf_serial
          g++ -O3 -std=c++11 -fopenmp cpp/omp/src/*.cpp -o build/mf_omp
          mpicxx -O3 -std=c++11 cpp/mpi/matFact.cpp cpp/mpi/src/*.cpp -o build/mf_mpi
          mpicxx -O3 -std=c++11 -fopenmp cpp/mpi-hybrid/matFact.cpp cpp/mpi-hybrid/src/*.cpp \
            -o build/mf_mpi_hybrid
          cargo build --release --manifest-path rust/Cargo.toml --workspace

      - name: Measure both toolchains
        env:
          REPS: ${{ github.event.inputs.reps || '3' }}
        run: python3 compare/scripts/measure_same_host.py

      - name: Plot Rust and the comparison
        if: always()
        run: |
          DATA_DIR=rust/compare/data PLOTS_DIR=rust/compare/plots \
            Rscript rust/compare/scripts/graphs.R
          Rscript compare/scripts/graphs_compare.R

      - name: Upload results
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: same-host-benchmark
          path: |
            compare/data/cpp/**
            compare/data/paired.csv
            rust/compare/data/**
            rust/compare/plots/**
            compare/plots/**

      - name: Commit same-host results
        if: ${{ github.event.inputs.commit == 'true' }}
        run: |
          git config user.name  "github-actions[bot]"
          git config user.email "github-actions[bot]@users.noreply.github.com"
          git add compare/data rust/compare/data rust/compare/plots compare/plots
          if git diff --cached --quiet; then
            echo "No same-host benchmark changes to commit."
          else
            git commit -m "Update same-host Rust and C++ benchmark [skip ci]"
            git push
          fi
```

- [ ] **Step 3: Commit**

```bash
git add .github/workflows/tests.yml .github/workflows/benchmark-same-host.yml
git commit -m "ci: test Rust and measure it beside C++"
```

---

### Task 4: README and the solver-variants note

**Files:**
- Modify: `README.md`
- Modify: `openspec/specs/solver-variants/spec.md`
- Test: the commands in the new README section are the ones Task 3 builds

**Interfaces:**
- Consumes: binary names and paths from the earlier plans and from Task 1
- Produces: a root README that still documents the C++ build and also documents the Rust build and the same-host plots

- [ ] **Step 1: Insert the Rust section without replacing the C++ section**

In `README.md`, after the `OMP_NUM_THREADS=2 mpirun -np 2 ./build/mf_mpi_hybrid instances/inst0.in` block and before `## Write-ups`, insert:

```markdown
## Rust solvers

The Rust workspace in `rust/` implements the same four models beside the C++ solvers.

```sh
cargo build --release --manifest-path rust/Cargo.toml --workspace
./rust/target/release/mf-serial instances/inst0.in
OMP_NUM_THREADS=4 ./rust/target/release/mf-threads instances/inst0.in
mpirun -np 4 ./rust/target/release/mf-mpi instances/inst0.in
OMP_NUM_THREADS=2 mpirun --bind-to none -np 2 ./rust/target/release/mf-hybrid instances/inst0.in
```

`cargo test --manifest-path rust/Cargo.toml --workspace --release` is the Rust check. The MPI crates need a system MPI, `libclang`, and `pkg-config`.

Rust timings are `rust/compare/data`, written by `rust/compare/scripts/benchmark.py`. The C++ timings already in `cpp/compare/data` and the plots in `cpp/compare/plots` stay the measurement at commit `54b0739`. A same-host comparison of the two toolchains is one run of `compare/scripts/measure_same_host.py` after both are built. That script writes a fresh C++ series to `compare/data/cpp`, the Rust series to `rust/compare/data`, and `compare/data/paired.csv`. It does not modify `cpp/compare/data`. Rust speedup plots are `Rscript rust/compare/scripts/graphs.R`, which writes `rust/compare/plots`. The C++ versus Rust time and speedup charts are `Rscript compare/scripts/graphs_compare.R`, which writes `compare/plots/time.bar.png`, `compare/plots/time.line.png`, `compare/plots/speedup.bar.png`, and `compare/plots/speedup.line.png`. Speedup on those charts is C++ seconds divided by Rust seconds.
```

- [ ] **Step 2: Record that Rust ships beside C++**

Append this requirement to `openspec/specs/solver-variants/spec.md`:

```markdown
### Requirement: Rust solvers ship beside the C++ solvers

The repository SHALL keep the C++ solver sources, their tests, and the committed C++ plots, and SHALL also ship a Rust workspace under `rust/` that meets the same recommendation contract.

#### Scenario: C++ tests still run

- **WHEN** the C++ CI job runs
- **THEN** it builds and tests `cpp/serial`, `cpp/omp`, `cpp/mpi`, and `cpp/mpi-hybrid`

#### Scenario: Rust tests run on their own

- **WHEN** the Rust CI job runs
- **THEN** it tests the workspace under `rust/` and does not compile the C++ solvers

#### Scenario: Three compare trees

- **WHEN** the repository layout is inspected
- **THEN** `cpp/compare` holds the C++ benchmark and the committed macOS measurement, `rust/compare` holds the Rust benchmark and its speedup plots, and `compare/` holds only the same-host C++ versus Rust comparison

#### Scenario: Shared code is not a variant crate

- **WHEN** one of `mf-serial`, `mf-threads`, `mf-mpi`, or `mf-hybrid` is removed from the workspace
- **THEN** the other three still build against `mf-core`, and none of them depends on another variant crate
```

- [ ] **Step 3: Commit**

```bash
git add README.md openspec/specs/solver-variants/spec.md
git commit -m "docs: describe the Rust solvers beside the C++ build"
```

---

### Task 5: Produce the Rust plots and the comparison

**Files:**
- Create: `compare/data/cpp/comparison.{serial,omp,mpi,hybrid}.csv`
- Create: `compare/data/cpp/benchmark-config.json`
- Create: `rust/compare/data/comparison.{serial,omp,mpi,hybrid}.csv`
- Create: `rust/compare/data/benchmark-config.json`
- Create: `compare/data/paired.csv`
- Create: `rust/compare/plots/time.bar.png`, `rust/compare/plots/time.line.png`, `rust/compare/plots/speedup.bar.png`, `rust/compare/plots/speedup.line.png`
- Create: `compare/plots/time.bar.png`, `compare/plots/time.line.png`, `compare/plots/speedup.bar.png`, `compare/plots/speedup.line.png`

**Interfaces:**
- Consumes: release binaries from plans 1–4 and the C++ binaries built by the commands below
- Produces: the files listed above, with `resultsAreCorrect` of 0 on every row and a numeric `rustOverCpp` on every paired row

- [ ] **Step 1: Build both toolchains from the repository root**

```bash
mkdir -p build
g++ -O3 -std=c++11 -fopenmp cpp/serial/src/*.cpp -o build/mf_serial
g++ -O3 -std=c++11 -fopenmp cpp/omp/src/*.cpp -o build/mf_omp
mpicxx -O3 -std=c++11 cpp/mpi/matFact.cpp cpp/mpi/src/*.cpp -o build/mf_mpi
mpicxx -O3 -std=c++11 -fopenmp cpp/mpi-hybrid/matFact.cpp cpp/mpi-hybrid/src/*.cpp -o build/mf_mpi_hybrid
cargo build --release --manifest-path rust/Cargo.toml --workspace
```

Expected: both sets of binaries exist. This run needs `g++`, OpenMPI, a Rust toolchain of 1.78 or newer, `libclang`, and `pkg-config`.

- [ ] **Step 2: Measure and plot**

Working directory: the repository root.

```bash
python3 compare/scripts/measure_same_host.py
Rscript rust/compare/scripts/graphs.R
Rscript compare/scripts/graphs_compare.R
```

Expected: `measure_same_host.py` prints `all runs reproduced their reference output` twice (once from each `benchmark.py` invocation) and then `wrote compare/data/paired.csv`. Every `resultsAreCorrect` value in the eight comparison CSVs is `0`. Every `rustOverCpp` value is a number. `compare/data/cpp/benchmark-config.json` has `"toolchain": "c++"`. `rust/compare/data/benchmark-config.json` has `"toolchain": "rust"`. The four Rust PNGs and the four comparison PNGs exist and are non-empty. `graphs.R` for the Rust series prints `Wrote plots to` a path ending in `rust/compare/plots`.

The three default instances at three repetitions, for both toolchains, is the whole measurement. Do not point either series at `cpp/compare/data`.

- [ ] **Step 3: Confirm the macOS dataset is unchanged**

```bash
git diff --exit-code -- cpp/compare/data/comparison.serial.csv cpp/compare/data/comparison.omp.csv cpp/compare/data/comparison.mpi.csv cpp/compare/data/comparison.hybrid.csv cpp/compare/data/benchmark-config.json cpp/compare/plots/time.bar.png cpp/compare/plots/time.line.png cpp/compare/plots/speedup.bar.png cpp/compare/plots/speedup.line.png
git diff --exit-code -- cpp .github/workflows/benchmark.yml
```

Expected: both commands exit 0. The measurement did not change C++ sources, the macOS files, or `.github/workflows/benchmark.yml`. `build/` stays untracked because `**/build/*` is ignored.

- [ ] **Step 4: Commit the new evidence only**

```bash
git add compare/data rust/compare/data rust/compare/plots compare/plots
git commit -m "bench: compare Rust and C++ on one machine"
```
