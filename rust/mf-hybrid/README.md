# mf-hybrid

MPI processes on the same 2D grid as `mf-mpi`, with threads inside each rank.

```sh
cargo build --release --manifest-path rust/Cargo.toml -p mf-hybrid
OMP_NUM_THREADS=2 mpirun --bind-to none -np 2 ./rust/target/release/mf-hybrid instances/inst0.in
```

Unset `OMP_NUM_THREADS` runs one thread per rank. The local gradient is split into that many contiguous chunks of the rank's non-zeros. The chunks are added in chunk order on the main thread, and only then does that thread call the row and column all-reduces. `--bind-to none` keeps OpenMPI from pinning every thread of a rank to one core.

## Memory per rank

The pure-MPI table in `rust/mf-mpi/README.md` still applies. On top of it, a run with `T` threads keeps `T` private copies of the local `dL` and `dR` for the duration of the local loop. Each copy is `u_local * features + features * i_local` doubles. The copies are dropped before the all-reduce.
