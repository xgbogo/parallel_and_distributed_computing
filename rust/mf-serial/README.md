# mf-serial

Single-threaded matrix factorisation. This is the baseline the other solvers are compared with.

Build and run from the repository root:

```sh
cargo build --release --manifest-path rust/Cargo.toml -p mf-serial
./rust/target/release/mf-serial instances/inst0.in
```

The program prints one item index per user. `instances/inst0.out` is the reference. Thread-count variables are not read. The gradient update is the direct loop in `mf-core`: each observed entry adds its term onto `L` and `R` in file order.
