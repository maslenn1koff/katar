#![no_std]
#![allow(non_upper_case_globals, non_camel_case_types)]

pub mod traits;

pub mod prelude {
    pub use crate::traits::*;
}
