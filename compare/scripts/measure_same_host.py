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
