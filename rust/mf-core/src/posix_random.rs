/// glibc TYPE_3 `random` / `srandom`. Degree 31, separation 3.
/// `next_f64` divides by `RAND_MAX` (`2147483647`), matching `RAND01` in
/// `cpp/serial/src/initialLR.cpp`.
#[derive(Debug)]
pub struct PosixRandom {
    state: [u32; 31],
    fptr: usize,
    rptr: usize,
}

impl PosixRandom {
    pub fn seed(seed: u32) -> Self {
        let seed = if seed == 0 { 1 } else { seed };
        let mut state = [0u32; 31];
        state[0] = seed;
        let mut word = seed as i32;
        for slot in state.iter_mut().skip(1) {
            let hi = word / 127773;
            let lo = word % 127773;
            word = 16807 * lo - 2836 * hi;
            if word < 0 {
                word += 2147483647;
            }
            *slot = word as u32;
        }
        let mut rng = Self {
            state,
            fptr: 3,
            rptr: 0,
        };
        for _ in 0..310 {
            rng.next_u31();
        }
        rng
    }

    pub fn next_u31(&mut self) -> u32 {
        let val = self.state[self.fptr].wrapping_add(self.state[self.rptr]);
        self.state[self.fptr] = val;
        let result = val >> 1;
        self.fptr += 1;
        if self.fptr >= 31 {
            self.fptr = 0;
            self.rptr += 1;
        } else {
            self.rptr += 1;
            if self.rptr >= 31 {
                self.rptr = 0;
            }
        }
        result
    }

    pub fn next_f64(&mut self) -> f64 {
        self.next_u31() as f64 / 2147483647.0
    }
}

#[cfg(test)]
mod tests {
    use super::PosixRandom;

    #[test]
    fn srandom_1_matches_glibc_type3() {
        let mut rng = PosixRandom::seed(1);
        let draws: Vec<u32> = (0..8).map(|_| rng.next_u31()).collect();
        assert_eq!(
            draws,
            vec![
                1804289383, 846930886, 1681692777, 1714636915, 1957747793, 424238335,
                719885386, 1649760492,
            ]
        );
    }

    #[test]
    fn seed_zero_matches_seed_one() {
        let mut zero = PosixRandom::seed(0);
        let mut one = PosixRandom::seed(1);
        assert_eq!(zero.next_u31(), one.next_u31());
    }
}
