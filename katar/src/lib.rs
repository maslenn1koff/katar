#![no_std]
#![allow(non_camel_case_types, non_upper_case_globals)]

mod backend;
pub mod traits;

pub mod prelude {
    pub use crate::traits::*;
}
