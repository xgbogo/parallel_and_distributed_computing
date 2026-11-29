use crate::{Factors, Instance};

pub fn recommend(instance: &Instance, factors: &Factors) -> Vec<i32> {
    let users = instance.users as usize;
    let items = instance.items as usize;
    let features = instance.features as usize;
    let mut masked = vec![Vec::<i32>::new(); users];
    for index in 0..instance.user_index.len() {
        masked[instance.user_index[index] as usize].push(instance.item_index[index]);
    }
    let mut recommendations = Vec::with_capacity(users);
    for user in 0..users {
        let mut row = vec![0.0; items];
        for feature in 0..features {
            let lik = factors.l[user * features + feature];
            for item in 0..items {
                row[item] += lik * factors.r[feature * items + item];
            }
        }
        for item in &masked[user] {
            row[*item as usize] = 0.0;
        }
        let mut max = 0.0;
        let mut arg = 0i32;
        for (item, prediction) in row.iter().enumerate() {
            if *prediction > max {
                max = *prediction;
                arg = item as i32;
            }
        }
        recommendations.push(arg);
    }
    recommendations
}

pub fn format_recommendations(items: &[i32]) -> String {
    let mut out = String::new();
    for item in items {
        out.push_str(&item.to_string());
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{format_recommendations, recommend};
    use crate::{parse_instance, Factors};

    #[test]
    fn tie_keeps_the_lower_item_and_a_non_positive_row_is_zero() {
        let instance = parse_instance(
            "\
0
0.1
1
2 3 1
0 0 9.0
",
        )
        .unwrap();
        let factors = Factors {
            l: vec![1.0, 0.0],
            r: vec![4.0, 1.0, 1.0],
        };
        assert_eq!(recommend(&instance, &factors), vec![1, 0]);
    }

    #[test]
    fn format_writes_one_integer_per_line() {
        assert_eq!(format_recommendations(&[1, 1, 0]), "1\n1\n0\n");
    }
}
