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
