#![no_std]
#![allow(non_camel_case_types, non_upper_case_globals)]

mod backend;
pub mod traits;

pub mod prelude {
    pub use crate::traits::*;
    pub use crate::{SimdContext, SimdOp};
}

#[derive(Clone, Copy)]
enum Backend {
    ScalarFallback,
}

/// An operation that can be executed using a SIMD backend.
pub trait SimdOp {
    /// The operation's return type.
    type Result;

    /// Executes the operation using the provided SIMD backend.
    fn call<S: crate::traits::Simd>(self, simd: S) -> Self::Result;
}

/// Provides access to SIMD operations through backend dispatch.
#[derive(Clone, Copy)]
pub struct SimdContext {
    backend: Backend,
}

impl Default for SimdContext {
    fn default() -> Self {
        Self::new()
    }
}

impl SimdContext {
    /// Create with best available backend.
    pub fn new() -> Self {
        Self::with_fallback()
    }

    /// Create with fallback backend.
    pub fn with_fallback() -> Self {
        Self { backend: Backend::ScalarFallback }
    }

    /// Executes an operation using the selected backend.
    #[inline(always)]
    pub fn dispatch<Op: SimdOp>(self, op: Op) -> Op::Result {
        match self.backend {
            Backend::ScalarFallback => op.call(backend::fallback::Scalar),
        }
    }
}
