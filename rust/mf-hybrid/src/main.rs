use std::slice;
use std::sync::Barrier;

use mpi::collective::{CommunicatorCollectives, SystemOperation};
use mpi::topology::Communicator;
use mpi::traits::*;
use mpi::Count;
use mpi::Threading;

use mf_core::{
    assign_nonzeros, block_low, block_size, combine_row, format_recommendations,
    initial_factor_slice, load_instance, local_argmax, Cell, LocalChoice,
};

#[derive(Clone, Copy)]
struct SharedF64(*mut f64);

impl SharedF64 {
    fn get(self) -> *mut f64 {
        self.0
    }
}

// Moved onto a worker. The worker only dereferences it before the barrier that
// publishes the chunk back to the main thread.
unsafe impl Send for SharedF64 {}

fn dims_create(nprocs: i32) -> (i32, i32) {
    let mut dims = [0i32, 0i32];
    let err = unsafe { mpi::ffi::MPI_Dims_create(nprocs, 2, dims.as_mut_ptr()) };
    assert_eq!(err, 0, "MPI_Dims_create");
    (dims[0], dims[1])
}

fn scatter_doubles<C>(
    comm: &C,
    send: Option<&[f64]>,
    counts: &[Count],
    displs: &[Count],
    recv_len: usize,
) -> Vec<f64>
where
    C: Communicator,
{
    let root = comm.process_at_rank(0);
    let mut recv = vec![0.0; recv_len];
    if recv_len == 0
        && send.map(|buf| buf.is_empty()).unwrap_or(true)
        && counts.iter().all(|count| *count == 0)
    {
        return recv;
    }
    if comm.rank() == 0 {
        let send = send.unwrap();
        let partition = mpi::datatype::Partition::new(send, counts.to_vec(), displs);
        root.scatter_varcount_into_root(&partition, &mut recv[..]);
    } else {
        root.scatter_varcount_into(&mut recv[..]);
    }
    recv
}

fn scatter_ints<C>(
    comm: &C,
    send: Option<&[i32]>,
    counts: &[Count],
    displs: &[Count],
    recv_len: usize,
) -> Vec<i32>
where
    C: Communicator,
{
    let root = comm.process_at_rank(0);
    let mut recv = vec![0; recv_len];
    if recv_len == 0
        && send.map(|buf| buf.is_empty()).unwrap_or(true)
        && counts.iter().all(|count| *count == 0)
    {
        return recv;
    }
    if comm.rank() == 0 {
        let send = send.unwrap();
        let partition = mpi::datatype::Partition::new(send, counts.to_vec(), displs);
        root.scatter_varcount_into_root(&partition, &mut recv[..]);
    } else {
        root.scatter_varcount_into(&mut recv[..]);
    }
    recv
}

fn allreduce_sum<C>(comm: &C, values: &[f64]) -> Vec<f64>
where
    C: CommunicatorCollectives,
{
    if values.is_empty() {
        return Vec::new();
    }
    let mut summed = vec![0.0; values.len()];
    comm.all_reduce_into(values, &mut summed[..], SystemOperation::sum());
    summed
}

fn reduce_gradient<'a, C>(comm: &C, values: &'a mut [f64], scratch: &'a mut [f64]) -> &'a [f64]
where
    C: CommunicatorCollectives + Communicator,
{
    if values.is_empty() || comm.size() == 1 {
        return values;
    }
    comm.all_reduce_into(&values[..], scratch, SystemOperation::sum());
    scratch
}

fn thread_count(provided: mpi::Threading, rank: i32) -> Result<usize, &'static str> {
    if provided != mpi::Threading::Funneled
        && provided != mpi::Threading::Serialized
        && provided != mpi::Threading::Multiple
    {
        if rank == 0 && std::env::var_os("OMP_NUM_THREADS").is_some() {
            eprintln!("mf-hybrid: MPI lacks THREAD_FUNNELED; running one thread");
        }
        return Ok(1);
    }
    match std::env::var("OMP_NUM_THREADS") {
        Err(_) => Ok(1),
        Ok(value) if value.is_empty() => Ok(1),
        Ok(value) => value
            .parse::<usize>()
            .ok()
            .filter(|count| *count >= 1)
            .ok_or("mf-hybrid: OMP_NUM_THREADS must be a positive integer"),
    }
}

fn local_partials(
    cell: &mf_core::Cell,
    l: &[f64],
    r: &[f64],
    features: i32,
    alpha: f64,
    threads: usize,
) -> (Vec<f64>, Vec<f64>) {
    let features = features as usize;
    let i_local = cell.i_local as usize;
    let l_len = cell.u_local as usize * features;
    let r_len = features * i_local;
    if l_len == 0 || r_len == 0 || cell.local_user.is_empty() {
        return (vec![0.0; l_len], vec![0.0; r_len]);
    }
    let threads = threads.max(1).min(cell.local_user.len());
    if threads == 1 {
        let mut dl = vec![0.0; l_len];
        let mut dr = vec![0.0; r_len];
        for index in 0..cell.local_user.len() {
            let user = cell.local_user[index] as usize;
            let item = cell.local_item[index] as usize;
            let mut prediction = 0.0;
            for feature in 0..features {
                prediction += l[user * features + feature] * r[feature * i_local + item];
            }
            let delta = cell.value[index] - prediction;
            for feature in 0..features {
                dl[user * features + feature] +=
                    alpha * (2.0 * delta * r[feature * i_local + item]);
                dr[feature * i_local + item] +=
                    alpha * (2.0 * delta * l[user * features + feature]);
            }
        }
        return (dl, dr);
    }
    let nnz = cell.local_user.len();
    let chunk = nnz.div_ceil(threads);
    let mut partial_l: Vec<Vec<f64>> = (0..threads).map(|_| vec![0.0; l_len]).collect();
    let mut partial_r: Vec<Vec<f64>> = (0..threads).map(|_| vec![0.0; r_len]).collect();
    std::thread::scope(|scope| {
        let mut parts_l = partial_l.iter_mut();
        let mut parts_r = partial_r.iter_mut();
        let mut handles = Vec::new();
        for thread in 0..threads {
            let start = thread * chunk;
            let end = ((thread + 1) * chunk).min(nnz);
            let dl = parts_l.next().unwrap();
            let dr = parts_r.next().unwrap();
            handles.push(scope.spawn(move || {
                for index in start..end {
                    let user = cell.local_user[index] as usize;
                    let item = cell.local_item[index] as usize;
                    let mut prediction = 0.0;
                    for feature in 0..features {
                        prediction += l[user * features + feature] * r[feature * i_local + item];
                    }
                    let delta = cell.value[index] - prediction;
                    for feature in 0..features {
                        dl[user * features + feature] +=
                            alpha * (2.0 * delta * r[feature * i_local + item]);
                        dr[feature * i_local + item] +=
                            alpha * (2.0 * delta * l[user * features + feature]);
                    }
                }
            }));
        }
        for handle in handles {
            handle.join().expect("hybrid gradient chunk");
        }
    });
    let mut dl = vec![0.0; l_len];
    let mut dr = vec![0.0; r_len];
    for thread in 0..threads {
        for index in 0..l_len {
            dl[index] += partial_l[thread][index];
        }
        for index in 0..r_len {
            dr[index] += partial_r[thread][index];
        }
    }
    (dl, dr)
}

fn accumulate_chunk(
    dl: &mut [f64],
    dr: &mut [f64],
    l: &[f64],
    r: &[f64],
    cell: &Cell,
    features: usize,
    i_local: usize,
    alpha: f64,
    start: usize,
    end: usize,
) {
    dl.fill(0.0);
    dr.fill(0.0);
    for index in start..end {
        let user = cell.local_user[index] as usize;
        let item = cell.local_item[index] as usize;
        let mut prediction = 0.0;
        for feature in 0..features {
            prediction += l[user * features + feature] * r[feature * i_local + item];
        }
        let delta = cell.value[index] - prediction;
        for feature in 0..features {
            dl[user * features + feature] += alpha * (2.0 * delta * r[feature * i_local + item]);
            dr[feature * i_local + item] += alpha * (2.0 * delta * l[user * features + feature]);
        }
    }
}

fn iterate<Row, Col>(
    cell: &Cell,
    factors: &mut mf_core::Factors,
    features: i32,
    alpha: f64,
    iterations: i32,
    threads: usize,
    row_comm: &Row,
    col_comm: &Col,
) where
    Row: CommunicatorCollectives,
    Col: CommunicatorCollectives,
{
    let l_len = factors.l.len();
    let r_len = factors.r.len();
    let nnz = cell.local_user.len();
    let threads = if nnz == 0 || l_len == 0 || r_len == 0 {
        1
    } else {
        threads.max(1).min(nnz)
    };
    if threads == 1 {
        for _ in 0..iterations {
            let (dl, dr) = local_partials(cell, &factors.l, &factors.r, features, alpha, 1);
            let dl = allreduce_sum(row_comm, &dl);
            let dr = allreduce_sum(col_comm, &dr);
            for index in 0..l_len {
                factors.l[index] += dl[index];
            }
            for index in 0..r_len {
                factors.r[index] += dr[index];
            }
        }
        return;
    }

    let features_us = features as usize;
    let i_local = cell.i_local as usize;
    let chunk = nnz.div_ceil(threads);
    let mut partial_l = vec![vec![0.0; l_len]; threads];
    let mut partial_r = vec![vec![0.0; r_len]; threads];
    let mut dl = vec![0.0; l_len];
    let mut dr = vec![0.0; r_len];
    let mut dl_sum = vec![0.0; l_len];
    let mut dr_sum = vec![0.0; r_len];
    let barrier = Barrier::new(threads);
    let l_ptr = SharedF64(factors.l.as_mut_ptr());
    let r_ptr = SharedF64(factors.r.as_mut_ptr());
    let partial_l_ptr: Vec<SharedF64> = partial_l
        .iter_mut()
        .map(|row| SharedF64(row.as_mut_ptr()))
        .collect();
    let partial_r_ptr: Vec<SharedF64> = partial_r
        .iter_mut()
        .map(|row| SharedF64(row.as_mut_ptr()))
        .collect();
    let spawned = threads - 1;

    // Workers compute a chunk, then the main thread (the one that called
    // MPI_Init) sums, allreduces, and writes L and R. Two barriers keep those
    // borrows from aliasing. MPI stays on this thread.
    std::thread::scope(|scope| {
        for thread in 0..spawned {
            let start = (thread * chunk).min(nnz);
            let end = ((thread + 1) * chunk).min(nnz);
            let dl_ptr = partial_l_ptr[thread];
            let dr_ptr = partial_r_ptr[thread];
            let barrier = &barrier;
            scope.spawn(move || {
                for _ in 0..iterations {
                    {
                        let l = unsafe { slice::from_raw_parts(l_ptr.get(), l_len) };
                        let r = unsafe { slice::from_raw_parts(r_ptr.get(), r_len) };
                        let dl = unsafe { slice::from_raw_parts_mut(dl_ptr.get(), l_len) };
                        let dr = unsafe { slice::from_raw_parts_mut(dr_ptr.get(), r_len) };
                        accumulate_chunk(
                            dl,
                            dr,
                            l,
                            r,
                            cell,
                            features_us,
                            i_local,
                            alpha,
                            start,
                            end,
                        );
                    }
                    barrier.wait();
                    barrier.wait();
                }
            });
        }

        let start = (spawned * chunk).min(nnz);
        let end = (threads * chunk).min(nnz);
        let main_l = partial_l_ptr[spawned];
        let main_r = partial_r_ptr[spawned];
        for _ in 0..iterations {
            {
                let l = unsafe { slice::from_raw_parts(l_ptr.get(), l_len) };
                let r = unsafe { slice::from_raw_parts(r_ptr.get(), r_len) };
                let dl_chunk = unsafe { slice::from_raw_parts_mut(main_l.get(), l_len) };
                let dr_chunk = unsafe { slice::from_raw_parts_mut(main_r.get(), r_len) };
                accumulate_chunk(
                    dl_chunk,
                    dr_chunk,
                    l,
                    r,
                    cell,
                    features_us,
                    i_local,
                    alpha,
                    start,
                    end,
                );
            }
            barrier.wait();

            dl.fill(0.0);
            dr.fill(0.0);
            for worker in 0..threads {
                let partial_l =
                    unsafe { slice::from_raw_parts(partial_l_ptr[worker].get(), l_len) };
                let partial_r =
                    unsafe { slice::from_raw_parts(partial_r_ptr[worker].get(), r_len) };
                for index in 0..l_len {
                    dl[index] += partial_l[index];
                }
                for index in 0..r_len {
                    dr[index] += partial_r[index];
                }
            }
            let dl_total = reduce_gradient(row_comm, &mut dl, &mut dl_sum);
            let dr_total = reduce_gradient(col_comm, &mut dr, &mut dr_sum);
            {
                let l = unsafe { slice::from_raw_parts_mut(l_ptr.get(), l_len) };
                let r = unsafe { slice::from_raw_parts_mut(r_ptr.get(), r_len) };
                for index in 0..l_len {
                    l[index] += dl_total[index];
                }
                for index in 0..r_len {
                    r[index] += dr_total[index];
                }
            }
            barrier.wait();
        }
    });
}

fn main() {
    let (universe, provided) =
        mpi::initialize_with_threading(Threading::Funneled).expect("MPI_Init_thread");
    let world = universe.world();
    let rank = world.rank();
    let threads = match thread_count(provided, rank) {
        Ok(threads) => threads,
        Err(message) => {
            if rank == 0 {
                eprintln!("{message}");
            }
            world.abort(1);
        }
    };

    let mut args = std::env::args();
    let argv0 = args.next().unwrap_or_else(|| "mf-hybrid".to_string());
    let Some(path) = args.next() else {
        if rank == 0 {
            eprintln!("usage: {argv0} <instance.in>");
        }
        world.abort(1);
    };

    let (pr, pc) = dims_create(world.size());
    let cart = world
        .create_cartesian_communicator(&[pr as Count, pc as Count], &[false, false], false)
        .expect("cartesian grid");
    let layout = cart.get_layout();
    let my_row = layout.coords[0] as i32;
    let my_col = layout.coords[1] as i32;
    let row_comm = cart.subgroup(&[false, true]);
    let col_comm = cart.subgroup(&[true, false]);

    let mut ok = 0i32;
    let mut header = [0i32; 5];
    let mut alpha = 0.0f64;
    let mut global_user = Vec::<i32>::new();
    let mut global_item = Vec::<i32>::new();
    let mut global_value = Vec::<f64>::new();
    if rank == 0 {
        match load_instance(&path) {
            Ok(instance) => {
                ok = 1;
                header = [
                    instance.iterations,
                    instance.features,
                    instance.users,
                    instance.items,
                    instance.user_index.len() as i32,
                ];
                alpha = instance.convergence;
                global_user = instance.user_index;
                global_item = instance.item_index;
                global_value = instance.value;
            }
            Err(_) => ok = 0,
        }
    }
    let root = world.process_at_rank(0);
    root.broadcast_into(&mut ok);
    if ok == 0 {
        if rank == 0 {
            eprintln!("mf-hybrid: could not read a valid instance from '{path}'");
        }
        world.abort(1);
    }
    root.broadcast_into(&mut header);
    root.broadcast_into(&mut alpha);
    let iterations = header[0];
    let features = header[1];
    let users = header[2];
    let items = header[3];

    let packed = if rank == 0 {
        Some(assign_nonzeros(
            users,
            items,
            pr,
            pc,
            &global_user,
            &global_item,
            &global_value,
        ))
    } else {
        None
    };
    drop(global_user);
    drop(global_item);
    drop(global_value);

    let ranks = (pr * pc) as usize;
    let mut counts = vec![0 as Count; ranks];
    let mut displs = vec![0 as Count; ranks];
    let mut send_user = Vec::<i32>::new();
    let mut send_item = Vec::<i32>::new();
    let mut send_value = Vec::<f64>::new();
    if let Some(cells) = packed.as_ref() {
        for (index, cell) in cells.iter().enumerate() {
            counts[index] = cell.local_user.len() as Count;
        }
        for index in 1..ranks {
            displs[index] = displs[index - 1] + counts[index - 1];
        }
        for cell in cells {
            send_user.extend_from_slice(&cell.local_user);
            send_item.extend_from_slice(&cell.local_item);
            send_value.extend_from_slice(&cell.value);
        }
    }
    let me = (my_row * pc + my_col) as usize;
    // Non-root does not know its count yet. Broadcast the count vector; it is
    // one integer per rank, not a copy of the factors.
    root.broadcast_into(&mut counts[..]);

    let local_user = scatter_ints(
        &world,
        if rank == 0 { Some(&send_user) } else { None },
        &counts,
        &displs,
        counts[me] as usize,
    );
    let local_item = scatter_ints(
        &world,
        if rank == 0 { Some(&send_item) } else { None },
        &counts,
        &displs,
        counts[me] as usize,
    );
    let local_value = scatter_doubles(
        &world,
        if rank == 0 { Some(&send_value) } else { None },
        &counts,
        &displs,
        counts[me] as usize,
    );
    drop(send_user);
    drop(send_item);
    drop(send_value);
    // `packed` is every cell. Drop it before the iteration so rank 0 keeps only
    // this rank's slice in `cell`.
    drop(packed);

    let cell = Cell {
        user_start: block_low(my_row, pr, users),
        u_local: block_size(my_row, pr, users),
        item_start: block_low(my_col, pc, items),
        i_local: block_size(my_col, pc, items),
        local_user,
        local_item,
        value: local_value,
    };
    let mut factors = initial_factor_slice(
        users,
        items,
        features,
        cell.user_start,
        cell.u_local,
        cell.item_start,
        cell.i_local,
    );

    if std::env::var_os("MATFACT_VERBOSE").is_some() && rank == 0 {
        eprintln!("mf-hybrid: grid {pr}x{pc}, {threads} thread(s)/rank");
    }

    iterate(
        &cell,
        &mut factors,
        features,
        alpha,
        iterations,
        threads,
        &row_comm,
        &col_comm,
    );

    let local = local_argmax(
        features,
        cell.u_local,
        cell.i_local,
        cell.item_start,
        &factors.l,
        &factors.r,
        &cell.local_user,
        &cell.local_item,
    );
    let winners = reduce_row(&row_comm, &local);
    if my_col == 0 {
        publish(&world, pr, pc, users, my_row, &winners);
    }
}

fn reduce_row<C>(row_comm: &C, local: &[LocalChoice]) -> Vec<i32>
where
    C: CommunicatorCollectives,
{
    if local.is_empty() {
        return Vec::new();
    }
    let values: Vec<f64> = local.iter().map(|choice| choice.value).collect();
    let items: Vec<i32> = local.iter().map(|choice| choice.item).collect();
    let peers = row_comm.size() as usize;
    let mut all_values = vec![0.0; values.len() * peers];
    let mut all_items = vec![0i32; items.len() * peers];
    row_comm.all_gather_into(&values[..], &mut all_values[..]);
    row_comm.all_gather_into(&items[..], &mut all_items[..]);
    let users = local.len();
    let mut columns = Vec::with_capacity(peers);
    for peer in 0..peers {
        let mut column = Vec::with_capacity(users);
        for user in 0..users {
            column.push(LocalChoice {
                value: all_values[peer * users + user],
                item: all_items[peer * users + user],
            });
        }
        columns.push(column);
    }
    combine_row(&columns)
}

fn publish<C>(world: &C, pr: i32, pc: i32, users: i32, my_row: i32, local_items: &[i32])
where
    C: Communicator,
{
    if world.rank() == 0 {
        let mut recommendations = vec![0i32; users as usize];
        let start = block_low(my_row, pr, users) as usize;
        recommendations[start..start + local_items.len()].copy_from_slice(local_items);
        for row in 0..pr {
            if row == my_row {
                continue;
            }
            let count = block_size(row, pr, users);
            if count == 0 {
                continue;
            }
            let source = row * pc;
            let (data, _status) = world.process_at_rank(source).receive_vec::<i32>();
            let start = block_low(row, pr, users) as usize;
            recommendations[start..start + count as usize].copy_from_slice(&data);
        }
        print!("{}", format_recommendations(&recommendations));
    } else if !local_items.is_empty() {
        world.process_at_rank(0).send(local_items);
    }
}
