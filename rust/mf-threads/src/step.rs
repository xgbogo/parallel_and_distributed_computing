use mf_core::{Factors, Instance};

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
                            dr[feature * items + item] +=
                                alpha * (2.0 * delta[index] * l_snapshot[user * features + feature]);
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

#[cfg(test)]
mod tests {
    use super::gradient_step_threaded;
    use mf_core::{format_recommendations, gradient_step, initial_factors, load_instance, recommend};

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
        assert_eq!(format_recommendations(&recommend(&instance, &factors)), expected);
    }
}
