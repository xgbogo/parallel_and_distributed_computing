use std::slice;
use std::sync::Barrier;

use mf_core::{Factors, Instance};

#[derive(Clone, Copy)]
struct SharedF64(*mut f64);

impl SharedF64 {
    fn get(self) -> *mut f64 {
        self.0
    }
}

// Moved across the team. Each thread only dereferences it on its side of a barrier.
unsafe impl Send for SharedF64 {}

pub fn gradient_step_threaded(instance: &Instance, factors: &mut Factors, threads: usize) {
    let threads = threads.max(1);
    if threads == 1 {
        mf_core::gradient_step(instance, factors);
        return;
    }
    let features = instance.features as usize;
    let items = instance.items as usize;
    let alpha = instance.convergence;
    let nnz = instance.user_index.len();
    let l_len = factors.l.len();
    let r_len = factors.r.len();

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

    let chunk = nnz.div_ceil(threads);
    let mut partial_l = vec![vec![0.0; l_len]; threads];
    let mut partial_r = vec![vec![0.0; r_len]; threads];
    let l_snapshot = factors.l.clone();
    let r_snapshot = factors.r.clone();

    std::thread::scope(|scope| {
        let handles: Vec<_> = partial_l
            .iter_mut()
            .zip(partial_r.iter_mut())
            .enumerate()
            .map(|(thread, (dl, dr))| {
                let start = thread * chunk;
                let end = ((thread + 1) * chunk).min(nnz);
                let delta = &delta;
                let user_index = &instance.user_index;
                let item_index = &instance.item_index;
                let l_snapshot = &l_snapshot;
                let r_snapshot = &r_snapshot;
                scope.spawn(move || {
                    for index in start..end {
                        let user = user_index[index] as usize;
                        let item = item_index[index] as usize;
                        for feature in 0..features {
                            dl[user * features + feature] +=
                                alpha * (2.0 * delta[index] * r_snapshot[feature * items + item]);
                            dr[feature * items + item] += alpha
                                * (2.0 * delta[index] * l_snapshot[user * features + feature]);
                        }
                    }
                })
            })
            .collect();
        for handle in handles {
            handle.join().expect("gradient chunk");
        }
    });

    for thread in 0..threads {
        for index in 0..l_len {
            factors.l[index] += partial_l[thread][index];
        }
        for index in 0..r_len {
            factors.r[index] += partial_r[thread][index];
        }
    }
}

pub fn factorise(instance: &Instance, factors: &mut Factors, threads: usize) {
    let threads = threads.max(1);
    if threads == 1 {
        for _ in 0..instance.iterations {
            mf_core::gradient_step(instance, factors);
        }
        return;
    }

    let features = instance.features as usize;
    let items = instance.items as usize;
    let alpha = instance.convergence;
    let nnz = instance.user_index.len();
    let l_len = factors.l.len();
    let r_len = factors.r.len();
    let chunk = nnz.div_ceil(threads);
    let mut delta = vec![0.0; nnz];
    let mut partial_l = vec![vec![0.0; l_len]; threads];
    let mut partial_r = vec![vec![0.0; r_len]; threads];
    let iterations = instance.iterations;
    let user_index = instance.user_index.as_slice();
    let item_index = instance.item_index.as_slice();
    let value = instance.value.as_slice();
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

    // One team for every iteration. Each barrier ends every shared borrow of L
    // and R before thread 0 writes them, so the raw slices do not alias.
    std::thread::scope(|scope| {
        let mut delta_rest = delta.as_mut_slice();
        for thread in 0..threads {
            let start = (thread * chunk).min(nnz);
            let end = ((thread + 1) * chunk).min(nnz);
            let (delta_chunk, tail) = delta_rest.split_at_mut(end - start);
            delta_rest = tail;
            let dl_ptr = partial_l_ptr[thread];
            let dr_ptr = partial_r_ptr[thread];
            let reduce_l = if thread == 0 {
                Some(partial_l_ptr.clone())
            } else {
                None
            };
            let reduce_r = if thread == 0 {
                Some(partial_r_ptr.clone())
            } else {
                None
            };
            let barrier = &barrier;
            scope.spawn(move || {
                for _ in 0..iterations {
                    let l = unsafe { slice::from_raw_parts(l_ptr.get(), l_len) };
                    let r = unsafe { slice::from_raw_parts(r_ptr.get(), r_len) };
                    for (offset, index) in (start..end).enumerate() {
                        let user = user_index[index] as usize;
                        let item = item_index[index] as usize;
                        let mut prediction = 0.0;
                        for feature in 0..features {
                            prediction += l[user * features + feature] * r[feature * items + item];
                        }
                        delta_chunk[offset] = value[index] - prediction;
                    }
                    drop(l);
                    drop(r);
                    barrier.wait();

                    let l = unsafe { slice::from_raw_parts(l_ptr.get(), l_len) };
                    let r = unsafe { slice::from_raw_parts(r_ptr.get(), r_len) };
                    let dl = unsafe { slice::from_raw_parts_mut(dl_ptr.get(), l_len) };
                    let dr = unsafe { slice::from_raw_parts_mut(dr_ptr.get(), r_len) };
                    dl.fill(0.0);
                    dr.fill(0.0);
                    for (offset, index) in (start..end).enumerate() {
                        let user = user_index[index] as usize;
                        let item = item_index[index] as usize;
                        let delta = delta_chunk[offset];
                        for feature in 0..features {
                            dl[user * features + feature] +=
                                alpha * (2.0 * delta * r[feature * items + item]);
                            dr[feature * items + item] +=
                                alpha * (2.0 * delta * l[user * features + feature]);
                        }
                    }
                    drop(l);
                    drop(r);
                    drop(dl);
                    drop(dr);
                    barrier.wait();

                    if thread == 0 {
                        let reduce_l = reduce_l.as_ref().expect("thread 0 reduce");
                        let reduce_r = reduce_r.as_ref().expect("thread 0 reduce");
                        let l = unsafe { slice::from_raw_parts_mut(l_ptr.get(), l_len) };
                        let r = unsafe { slice::from_raw_parts_mut(r_ptr.get(), r_len) };
                        for worker in 0..threads {
                            let partial_l =
                                unsafe { slice::from_raw_parts(reduce_l[worker].get(), l_len) };
                            let partial_r =
                                unsafe { slice::from_raw_parts(reduce_r[worker].get(), r_len) };
                            for index in 0..l_len {
                                l[index] += partial_l[index];
                            }
                            for index in 0..r_len {
                                r[index] += partial_r[index];
                            }
                        }
                    }
                    barrier.wait();
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::{factorise, gradient_step_threaded};
    use mf_core::{
        format_recommendations, gradient_step, initial_factors, load_instance, recommend,
    };

    fn instances_dir() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../instances")
    }

    fn inst0() -> mf_core::Instance {
        load_instance(instances_dir().join("inst0.in").to_str().unwrap()).unwrap()
    }

    #[test]
    fn one_thread_matches_the_serial_step_bit_for_bit() {
        let instance = inst0();
        let mut serial = initial_factors(instance.users, instance.items, instance.features);
        let mut threaded = serial.clone();
        gradient_step(&instance, &mut serial);
        gradient_step_threaded(&instance, &mut threaded, 1);
        assert_eq!(serial.l, threaded.l);
        assert_eq!(serial.r, threaded.r);
    }

    #[test]
    fn four_threads_recommend_the_inst0_reference() {
        let instance = inst0();
        let mut factors = initial_factors(instance.users, instance.items, instance.features);
        for _ in 0..instance.iterations {
            gradient_step_threaded(&instance, &mut factors, 4);
        }
        let expected = std::fs::read_to_string(instances_dir().join("inst0.out")).unwrap();
        assert_eq!(
            format_recommendations(&recommend(&instance, &factors)),
            expected
        );
    }

    #[test]
    fn persistent_team_matches_per_iteration_steps() {
        let instance = inst0();
        let mut stepped = initial_factors(instance.users, instance.items, instance.features);
        let mut persistent = stepped.clone();
        for _ in 0..instance.iterations {
            gradient_step_threaded(&instance, &mut stepped, 4);
        }
        factorise(&instance, &mut persistent, 4);
        assert_eq!(stepped.l, persistent.l);
        assert_eq!(stepped.r, persistent.r);
    }
}
