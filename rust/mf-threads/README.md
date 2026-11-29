# mf-threads

Shared-memory matrix factorisation. One process, several threads.

```sh
cargo build --release --manifest-path rust/Cargo.toml -p mf-threads
OMP_NUM_THREADS=4 ./rust/target/release/mf-threads instances/inst0.in
```

Unset `OMP_NUM_THREADS` runs one thread and calls the serial gradient loop. A count above one splits the observed entries into that many contiguous chunks, accumulates a private gradient per chunk, and adds the chunks back in chunk order. The recommendation scan is the serial argmax in `mf-core`.

This package does not use MPI. Its timings go to `rust/compare/data/comparison.omp.csv`. The file `cpp/compare/data/comparison.omp.csv` stays the C++ OpenMP measurement.
