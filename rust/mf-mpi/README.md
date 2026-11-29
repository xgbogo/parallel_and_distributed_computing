# mf-mpi

Pure MPI matrix factorisation. Parallelism is processes on a 2D grid. This package does not link a threading runtime and does not read `OMP_NUM_THREADS`.

```sh
cargo build --release --manifest-path rust/Cargo.toml -p mf-mpi
mpirun -np 4 ./rust/target/release/mf-mpi instances/inst0.in
```

`MPI_Dims_create` picks the grid. Reorder is off, so rank `r` is row `r / Pc`, column `r % Pc`. A non-zero `(u, i)` is owned by `block_owner(u) * Pc + block_owner(i)`. Each iteration sums `dL` on the row communicator and `dR` on the column communicator.

## Memory per rank

| allocation | size per rank |
|---|---|
| `L` and `dL` | `u_local * features` doubles, twice |
| `R` and `dR` | `features * i_local` doubles, twice |
| prediction block | `u_local * i_local` doubles |
| local non-zeros | three arrays of that cell's count |

`u_local` is the user block (`users / Pr`) and `i_local` is the item block (`items / Pc`). The prediction block is the large term on the committed instances: for `inst200-10000-50-100-300` a single rank's block at one process is 200 by 10000 doubles, and it shrinks by about `P` as the grid grows. Rank 0 holds the full non-zero list only while building the scatter buffers. The hybrid solver adds a private gradient per extra thread; this package does not.
