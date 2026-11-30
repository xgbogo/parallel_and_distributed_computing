use crate::{Instance, PosixRandom};

#[derive(Debug, Clone, PartialEq)]
pub struct Factors {
    pub l: Vec<f64>,
    pub r: Vec<f64>,
}

pub fn initial_factors(users: i32, items: i32, features: i32) -> Factors {
    let mut rng = PosixRandom::seed(1);
    let scale = f64::from(features);
    let l_len = users as usize * features as usize;
    let r_len = features as usize * items as usize;
    let mut l = Vec::with_capacity(l_len);
    let mut r = Vec::with_capacity(r_len);
    for _ in 0..l_len {
        l.push(rng.next_f64() / scale);
    }
    for _ in 0..r_len {
        r.push(rng.next_f64() / scale);
    }
    Factors { l, r }
}

pub fn gradient_step(instance: &Instance, factors: &mut Factors) {
    let features = instance.features as usize;
    let items = instance.items as usize;
    let alpha = instance.convergence;
    let nnz = instance.user_index.len();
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
    let store_l = factors.l.clone();
    let store_r = factors.r.clone();
    for index in 0..nnz {
        let user = instance.user_index[index] as usize;
        let item = instance.item_index[index] as usize;
        for feature in 0..features {
            factors.l[user * features + feature] +=
                alpha * (2.0 * delta[index] * store_r[feature * items + item]);
            factors.r[feature * items + item] +=
                alpha * (2.0 * delta[index] * store_l[user * features + feature]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{gradient_step, initial_factors};
    use crate::parse_instance;

    #[test]
    fn first_six_l_entries_for_three_users_and_two_features() {
        let factors = initial_factors(3, 5, 2);
        let scale = 2.0;
        let expected = [
            1804289383.0_f64 / 2147483647.0 / scale,
            846930886.0 / 2147483647.0 / scale,
            1681692777.0 / 2147483647.0 / scale,
            1714636915.0 / 2147483647.0 / scale,
            1957747793.0 / 2147483647.0 / scale,
            424238335.0 / 2147483647.0 / scale,
        ];
        assert_eq!(factors.l.len(), 6);
        assert_eq!(factors.r.len(), 10);
        for (got, want) in factors.l.iter().zip(expected) {
            assert_eq!(*got, want);
        }
    }

    #[test]
    fn one_step_matches_the_direct_serial_update() {
        let instance = parse_instance(
            "\
1
0.5
1
1 1 1
0 0 1.0
",
        )
        .unwrap();
        let mut factors = initial_factors(1, 1, 1);
        let l0 = factors.l[0];
        let r0 = factors.r[0];
        gradient_step(&instance, &mut factors);
        let delta = 1.0 - l0 * r0;
        assert_eq!(factors.l[0], l0 + 0.5 * (2.0 * delta * r0));
        assert_eq!(factors.r[0], r0 + 0.5 * (2.0 * delta * l0));
    }
}
