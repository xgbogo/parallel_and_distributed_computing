
use crate::{Factors, PosixRandom};

pub fn block_low(id: i32, p: i32, n: i32) -> i32 {
    ((id as i64) * (n as i64) / (p as i64)) as i32
}

pub fn block_size(id: i32, p: i32, n: i32) -> i32 {
    block_low(id + 1, p, n) - block_low(id, p, n)
}

pub fn block_owner(index: i32, p: i32, n: i32) -> i32 {
    (((p as i64) * ((index as i64) + 1) - 1) / (n as i64)) as i32
}

#[derive(Debug, Clone, PartialEq)]
pub struct Cell {
    pub user_start: i32,
    pub u_local: i32,
    pub item_start: i32,
    pub i_local: i32,
    pub local_user: Vec<i32>,
    pub local_item: Vec<i32>,
    pub value: Vec<f64>,
}

pub fn assign_nonzeros(
    users: i32,
    items: i32,
    pr: i32,
    pc: i32,
    user_index: &[i32],
    item_index: &[i32],
    value: &[f64],
) -> Vec<Cell> {
    let ranks = (pr * pc) as usize;
    let mut cells = Vec::with_capacity(ranks);
    for row in 0..pr {
        for col in 0..pc {
            cells.push(Cell {
                user_start: block_low(row, pr, users),
                u_local: block_size(row, pr, users),
                item_start: block_low(col, pc, items),
                i_local: block_size(col, pc, items),
                local_user: Vec::new(),
                local_item: Vec::new(),
                value: Vec::new(),
            });
        }
    }
    for index in 0..user_index.len() {
        let row = block_owner(user_index[index], pr, users);
        let col = block_owner(item_index[index], pc, items);
        let cell = &mut cells[(row * pc + col) as usize];
        cell.local_user.push(user_index[index] - cell.user_start);
        cell.local_item.push(item_index[index] - cell.item_start);
        cell.value.push(value[index]);
    }
    cells
}

pub fn initial_factor_slice(
    users: i32,
    items: i32,
    features: i32,
    user_start: i32,
    u_local: i32,
    item_start: i32,
    i_local: i32,
) -> Factors {
    let mut rng = PosixRandom::seed(1);
    let scale = f64::from(features);
    let mut l = vec![0.0; u_local as usize * features as usize];
    for user in 0..users {
        for feature in 0..features {
            let value = rng.next_f64() / scale;
            if user >= user_start && user < user_start + u_local {
                let local = (user - user_start) as usize;
                l[local * features as usize + feature as usize] = value;
            }
        }
    }
    let mut r = vec![0.0; features as usize * i_local as usize];
    for feature in 0..features {
        for item in 0..items {
            let value = rng.next_f64() / scale;
            if item >= item_start && item < item_start + i_local {
                r[feature as usize * i_local as usize + (item - item_start) as usize] = value;
            }
        }
    }
    Factors { l, r }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalChoice {
    pub value: f64,
    pub item: i32,
}

pub fn local_argmax(
    features: i32,
    u_local: i32,
    i_local: i32,
    item_start: i32,
    l: &[f64],
    r: &[f64],
    local_user: &[i32],
    local_item: &[i32],
) -> Vec<LocalChoice> {
    let features = features as usize;
    let u_local = u_local as usize;
    let i_local = i_local as usize;
    let mut block = vec![0.0; u_local * i_local];
    for user in 0..u_local {
        for feature in 0..features {
            let lik = l[user * features + feature];
            for item in 0..i_local {
                block[user * i_local + item] += lik * r[feature * i_local + item];
            }
        }
    }
    for index in 0..local_user.len() {
        let user = local_user[index] as usize;
        let item = local_item[index] as usize;
        block[user * i_local + item] = 0.0;
    }
    let mut choices = Vec::with_capacity(u_local);
    for user in 0..u_local {
        let mut max = 0.0;
        let mut arg = 0i32;
        for item in 0..i_local {
            let prediction = block[user * i_local + item];
            if prediction > max {
                max = prediction;
                arg = item_start + item as i32;
            }
        }
        choices.push(LocalChoice { value: max, item: arg });
    }
    choices
}

pub fn combine_row(columns: &[Vec<LocalChoice>]) -> Vec<i32> {
    if columns.is_empty() {
        return Vec::new();
    }
    let users = columns[0].len();
    let mut winners = Vec::with_capacity(users);
    for user in 0..users {
        let mut best = columns[0][user];
        for column in columns.iter().skip(1) {
            let choice = column[user];
            if choice.value > best.value || (choice.value == best.value && choice.item < best.item) {
                best = choice;
            }
        }
        winners.push(best.item);
    }
    winners
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::{initial_factors, parse_instance, recommend, Factors};

    #[test]
    fn three_users_across_four_ranks_leave_the_first_block_empty() {
        assert_eq!(block_size(0, 4, 3), 0);
        assert_eq!(block_low(1, 4, 3), 0);
        assert_eq!(block_size(1, 4, 3), 1);
        assert_eq!(block_owner(0, 4, 3), 1);
        assert_eq!(block_owner(1, 4, 3), 2);
        assert_eq!(block_owner(2, 4, 3), 3);
    }

    #[test]
    fn full_slice_matches_serial_factors() {
        let serial = initial_factors(3, 5, 2);
        let slice = initial_factor_slice(3, 5, 2, 0, 3, 0, 5);
        assert_eq!(slice.l, serial.l);
        assert_eq!(slice.r, serial.r);
    }

    #[test]
    fn assignment_keeps_file_order_inside_the_owning_cell() {
        let instance = parse_instance(
            "\
0
0.1
1
3 5 2
0 0 1.0
2 4 4.0
",
        )
        .unwrap();
        let cells = assign_nonzeros(
            3,
            5,
            2,
            2,
            &instance.user_index,
            &instance.item_index,
            &instance.value,
        );
        assert_eq!(cells.len(), 4);
        let owner0 = block_owner(0, 2, 3) * 2 + block_owner(0, 2, 5);
        assert_eq!(cells[owner0 as usize].value, vec![1.0]);
        assert_eq!(cells[owner0 as usize].local_user, vec![0]);
        assert_eq!(cells[owner0 as usize].local_item, vec![0]);
    }

    #[test]
    fn local_argmax_on_a_full_cell_matches_recommend() {
        let instance = parse_instance(
            "\
0
0.1
1
1 2 1
0 0 9.0
",
        )
        .unwrap();
        let factors = Factors {
            l: vec![1.0],
            r: vec![3.0, 4.0],
        };
        let choices = local_argmax(1, 1, 2, 0, &factors.l, &factors.r, &[0], &[0]);
        assert_eq!(choices.len(), 1);
        assert_eq!(choices[0].item, recommend(&instance, &factors)[0]);
    }

    #[test]
    fn combine_row_breaks_ties_toward_the_lower_global_index() {
        let columns = vec![
            vec![
                LocalChoice { value: 1.0, item: 4 },
                LocalChoice { value: 0.0, item: 0 },
            ],
            vec![
                LocalChoice { value: 1.0, item: 2 },
                LocalChoice { value: -1.0, item: 7 },
            ],
        ];
        assert_eq!(combine_row(&columns), vec![2, 0]);
    }
}
