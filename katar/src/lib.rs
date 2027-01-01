#![no_std]
#![allow(non_upper_case_globals, non_camel_case_types)]

mod backend;
pub mod traits;

pub mod prelude {
    pub use crate::traits::*;
    pub use crate::{Backend, SimdContext, SimdOp};
}

/// An operation that can be executed using a SIMD backend.
pub trait SimdOp {
    /// The operation's return type.
    type Result;

    /// Executes the operation using the provided SIMD backend.
    fn call<S: crate::traits::Simd>(self, simd: S) -> Self::Result;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Backend {
    ScalarFallback,
}

#[derive(Clone, Copy)]
enum BackendKind {
    ScalarFallback,
}

#[derive(Clone, Copy)]
pub struct SimdContext {
    backend: BackendKind,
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
        Self {
            backend: BackendKind::ScalarFallback,
        }
    }

    /// Executes an operation using the selected backend.
    #[inline(always)]
    pub fn dispatch<Op: SimdOp>(self, op: Op) -> Op::Result {
        match self.backend {
            BackendKind::ScalarFallback => op.call(backend::fallback::Scalar),
        }
    }

    /// Returns the current backend.
    pub fn backend(self) -> Backend {
        match self.backend {
            BackendKind::ScalarFallback => Backend::ScalarFallback,
        }
    }
}
