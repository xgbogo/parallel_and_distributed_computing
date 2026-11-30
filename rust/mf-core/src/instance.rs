use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub struct InstanceError {
    pub message: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Instance {
    pub iterations: i32,
    pub convergence: f64,
    pub features: i32,
    pub users: i32,
    pub items: i32,
    pub user_index: Vec<i32>,
    pub item_index: Vec<i32>,
    pub value: Vec<f64>,
}

fn fail(message: impl Into<String>) -> InstanceError {
    InstanceError {
        message: message.into(),
    }
}

pub fn parse_instance(text: &str) -> Result<Instance, InstanceError> {
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() < 4 {
        return Err(fail("file ended before the 4 header lines"));
    }
    let iterations: i32 = lines[0]
        .trim()
        .parse()
        .map_err(|err| fail(format!("malformed instance file ({err})")))?;
    if iterations < 0 {
        return Err(fail("number of iterations must be non-negative"));
    }
    let convergence: f64 = lines[1]
        .trim()
        .parse()
        .map_err(|err| fail(format!("malformed instance file ({err})")))?;
    let features: i32 = lines[2]
        .trim()
        .parse()
        .map_err(|err| fail(format!("malformed instance file ({err})")))?;
    if features <= 0 {
        return Err(fail("number of features must be positive"));
    }
    let dims: Vec<&str> = lines[3].split_whitespace().collect();
    if dims.len() < 3 {
        return Err(fail("dimensions line needs 3 values"));
    }
    let users: i32 = dims[0]
        .parse()
        .map_err(|err| fail(format!("malformed instance file ({err})")))?;
    let items: i32 = dims[1]
        .parse()
        .map_err(|err| fail(format!("malformed instance file ({err})")))?;
    let nnz: i32 = dims[2]
        .parse()
        .map_err(|err| fail(format!("malformed instance file ({err})")))?;
    if users <= 0 || items <= 0 || nnz < 0 {
        return Err(fail("dimensions must be positive"));
    }
    let entries = &lines[4..];
    if entries.len() != nnz as usize {
        return Err(fail(format!(
            "expected {nnz} non-zero lines but found {}",
            entries.len()
        )));
    }

    let mut raw_user = Vec::with_capacity(entries.len());
    let mut raw_item = Vec::with_capacity(entries.len());
    let mut raw_value = Vec::with_capacity(entries.len());
    for line in entries {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 3 {
            return Err(fail("non-zero line needs 3 values"));
        }
        let user: i32 = cols[0]
            .parse()
            .map_err(|err| fail(format!("malformed instance file ({err})")))?;
        let item: i32 = cols[1]
            .parse()
            .map_err(|err| fail(format!("malformed instance file ({err})")))?;
        let value: f64 = cols[2]
            .parse()
            .map_err(|err| fail(format!("malformed instance file ({err})")))?;
        if user < 0 || user >= users || item < 0 || item >= items {
            return Err(fail("non-zero index out of range"));
        }
        raw_user.push(user);
        raw_item.push(item);
        raw_value.push(value);
    }

    let mut last = HashMap::<(i32, i32), f64>::new();
    for index in 0..raw_user.len() {
        last.insert((raw_user[index], raw_item[index]), raw_value[index]);
    }
    let value = (0..raw_user.len())
        .map(|index| last[&(raw_user[index], raw_item[index])])
        .collect();

    Ok(Instance {
        iterations,
        convergence,
        features,
        users,
        items,
        user_index: raw_user,
        item_index: raw_item,
        value,
    })
}

pub fn load_instance(path: &str) -> Result<Instance, InstanceError> {
    let text = std::fs::read_to_string(path).map_err(|_| InstanceError {
        message: format!("could not open '{path}'"),
    })?;
    parse_instance(&text)
}

#[cfg(test)]
mod tests {
    use super::{parse_instance, InstanceError};

    fn inst0_text() -> String {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../instances/inst0.in");
        std::fs::read_to_string(path).unwrap()
    }

    #[test]
    fn parses_inst0_header_and_entries() {
        let instance = parse_instance(&inst0_text()).unwrap();
        assert_eq!(instance.iterations, 5000);
        assert_eq!(instance.convergence, 0.001);
        assert_eq!(instance.features, 2);
        assert_eq!(instance.users, 3);
        assert_eq!(instance.items, 5);
        assert_eq!(instance.user_index, vec![0, 0, 1, 1, 2, 2, 2]);
        assert_eq!(instance.item_index, vec![0, 2, 2, 4, 1, 2, 3]);
        assert_eq!(instance.value, vec![2.0, 3.0, 3.0, 1.0, 5.0, 3.0, 4.0]);
    }

    #[test]
    fn duplicate_coordinate_keeps_both_entries_and_the_last_value() {
        let text = "\
1
0.5
1
1 1 2
0 0 1.0
0 0 5.0
";
        let instance = parse_instance(text).unwrap();
        assert_eq!(instance.user_index, vec![0, 0]);
        assert_eq!(instance.item_index, vec![0, 0]);
        assert_eq!(instance.value, vec![5.0, 5.0]);
    }

    #[test]
    fn rejects_a_short_file() {
        let err = parse_instance("1\n0.1\n").unwrap_err();
        assert_eq!(err.message, "file ended before the 4 header lines");
    }

    #[test]
    fn rejects_a_non_positive_dimension() {
        let text = "1\n0.1\n0\n1 1 0\n";
        let err = parse_instance(text).unwrap_err();
        assert_eq!(err.message, "number of features must be positive");
    }

    #[test]
    fn rejects_an_index_past_the_declared_size() {
        let text = "1\n0.1\n1\n1 1 1\n1 0 1.0\n";
        let err = parse_instance(text).unwrap_err();
        assert_eq!(err.message, "non-zero index out of range");
    }

    #[test]
    fn rejects_a_line_count_that_disagrees_with_the_header() {
        let text = "1\n0.1\n1\n1 1 1\n";
        let err = parse_instance(text).unwrap_err();
        assert_eq!(err.message, "expected 1 non-zero lines but found 0");
    }

    #[test]
    fn error_type_is_public() {
        let err = InstanceError {
            message: "could not open 'missing.in'".to_string(),
        };
        assert!(err.message.contains("missing.in"));
    }
}
