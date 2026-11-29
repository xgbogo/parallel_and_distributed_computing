mod factors;
mod grid;
mod instance;
mod posix_random;
mod recommend;

pub use factors::{gradient_step, initial_factors, Factors};
pub use grid::{
    assign_nonzeros, block_low, block_owner, block_size, combine_row, initial_factor_slice,
    local_argmax, Cell, LocalChoice,
};
pub use instance::{load_instance, parse_instance, Instance, InstanceError};
pub use posix_random::PosixRandom;
pub use recommend::{format_recommendations, recommend};
