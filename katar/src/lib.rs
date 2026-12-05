#![no_std]
#![allow(non_camel_case_types, non_upper_case_globals)]

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub use core_detect::is_x86_feature_detected;

mod backend;
pub mod traits;
pub mod utils;

pub mod prelude {
    pub use crate::traits::*;
    pub use crate::utils::*;
    pub use crate::{SimdContext, SimdOp};
}

#[derive(Clone, Copy)]
enum Backend {
    ScalarFallback,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Sse2,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Sse4_1,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx2Fma,
    #[cfg(feature = "avx512")]
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx512,
    #[cfg(feature = "avx512")]
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx512Ex,
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    Wasm32,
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
        #[cfg(target_arch = "aarch64")]
        {
            Self::with_neon()
        }

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            Self::with_wasm32()
        }

        #[cfg(all(target_arch = "wasm32", not(target_feature = "simd128")))]
        {
            Self::with_fallback()
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            #[cfg(feature = "avx512")]
            {
                Self::with_avx512()
                    .or(Self::with_avx2_fma())
                    .or(Self::with_sse41())
                    .or(Self::with_sse2())
                    .unwrap_or(Self::with_fallback())
            }

            #[cfg(not(feature = "avx512"))]
            {
                Self::with_avx2_fma().or(Self::with_sse41()).or(Self::with_sse2()).unwrap_or(Self::with_fallback())
            }
        }

        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64", target_arch = "wasm32")))]
        Self::with_fallback()
    }

    /// Create with fallback backend.
    pub fn with_fallback() -> Self {
        Self { backend: Backend::ScalarFallback }
    }

    /// Create with NEON backend.
    #[cfg(target_arch = "aarch64")]
    pub fn with_neon() -> Self {
        Self { backend: Backend::Neon }
    }

    /// Create with WASM32 backend.
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    pub fn with_wasm32() -> Self {
        Self { backend: Backend::Wasm32 }
    }

    /// Create with SSE2 backend.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    pub fn with_sse2() -> Option<Self> {
        if is_x86_feature_detected!("sse2") {
            return Some(Self { backend: Backend::Sse2 });
        }
        None
    }

    /// Create with SSE4.1 backend.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    pub fn with_sse41() -> Option<Self> {
        if is_x86_feature_detected!("sse2") && is_x86_feature_detected!("sse4.1") {
            return Some(Self { backend: Backend::Sse4_1 });
        }
        None
    }

    /// Create with AVX2 + FMA backend.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    pub fn with_avx2_fma() -> Option<Self> {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return Some(Self { backend: Backend::Avx2Fma });
        }
        None
    }

    /// Create with AVX512 backend.
    #[cfg(feature = "avx512")]
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    pub fn with_avx512() -> Option<Self> {
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512dq") {
            if is_x86_feature_detected!("avx512bitalg") && is_x86_feature_detected!("avx512cd") && is_x86_feature_detected!("avx512vpopcntdq") {
                return Some(Self { backend: Backend::Avx512Ex });
            } else {
                return Some(Self { backend: Backend::Avx512 });
            }
        }
        None
    }

    /// Executes an operation using the selected backend.
    #[inline(always)]
    pub fn dispatch<Op: SimdOp>(self, op: Op) -> Op::Result {
        match self.backend {
            #[cfg(feature = "avx512")]
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Backend::Avx512 => unsafe { backend::trampoline::trampoline_avx512(op) },
            #[cfg(feature = "avx512")]
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Backend::Avx512Ex => unsafe { backend::trampoline::trampoline_avx512ex(op) },
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Backend::Avx2Fma => unsafe { backend::trampoline::trampoline_avx2_fma(op) },
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Backend::Sse4_1 => unsafe { backend::trampoline::trampoline_sse4_1(op) },
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Backend::Sse2 => unsafe { backend::trampoline::trampoline_sse2(op) },
            #[cfg(target_arch = "aarch64")]
            Backend::Neon => unsafe { backend::trampoline::trampoline_neon(op) },
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            Backend::Wasm32 => op.call(backend::wasm32::Wasm),
            Backend::ScalarFallback => op.call(backend::fallback::Scalar),
        }
    }

    /// Returns the current backend.
    pub fn backend(self) -> &'static str {
        match self.backend {
            #[cfg(feature = "avx512")]
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Backend::Avx512 => "AVX-512",
            #[cfg(feature = "avx512")]
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Backend::Avx512Ex => "AVX-512EX",
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Backend::Avx2Fma => "AVX2+FMA",
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Backend::Sse4_1 => "SSE4.1",
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Backend::Sse2 => "SSE2",
            #[cfg(target_arch = "aarch64")]
            Backend::Neon => "NEON",
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            Backend::Wasm32 => "WASM32",
            Backend::ScalarFallback => "FALLBACK",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{SimdContext, SimdOp};
    use crate::traits::Simd;

    struct Answer;

    impl SimdOp for Answer {
        type Result = u32;

        fn call<S: Simd>(self, _simd: S) -> Self::Result {
            42
        }
    }

    struct FallbackLanes;

    impl SimdOp for FallbackLanes {
        type Result = [usize; 4];

        fn call<S: Simd>(self, _simd: S) -> Self::Result {
            [S::b8_lanes, S::b16_lanes, S::b32_lanes, S::b64_lanes]
        }
    }

    #[test]
    fn simd_context_dispatches() {
        assert_eq!(SimdContext::new().dispatch(Answer), 42);
        assert_eq!(SimdContext::default().dispatch(Answer), 42);
        assert_eq!(SimdContext::with_fallback().dispatch(Answer), 42);
        assert_eq!(SimdContext::with_fallback().dispatch(FallbackLanes), [16, 8, 4, 2]);
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn simd_context_detects_x86_backends() {
        let sse2 = crate::is_x86_feature_detected!("sse2");
        assert_eq!(SimdContext::with_sse2().is_some(), sse2);
        if let Some(context) = SimdContext::with_sse2() {
            assert_eq!(context.dispatch(Answer), 42);
        }

        let sse41 = sse2 && crate::is_x86_feature_detected!("sse4.1");
        assert_eq!(SimdContext::with_sse41().is_some(), sse41);
        if let Some(context) = SimdContext::with_sse41() {
            assert_eq!(context.dispatch(Answer), 42);
        }

        let avx2_fma = crate::is_x86_feature_detected!("avx2") && crate::is_x86_feature_detected!("fma");
        assert_eq!(SimdContext::with_avx2_fma().is_some(), avx2_fma);
        if let Some(context) = SimdContext::with_avx2_fma() {
            assert_eq!(context.dispatch(Answer), 42);
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn simd_context_selects_best_x86_backend() {
        let context = SimdContext::new();

        #[cfg(feature = "avx512")]
        {
            if SimdContext::with_avx512().is_some() {
                assert!(matches!(context.backend, super::Backend::Avx512 | super::Backend::Avx512Ex));
                return;
            }
        }

        if SimdContext::with_avx2_fma().is_some() {
            assert!(matches!(context.backend, super::Backend::Avx2Fma));
        } else if SimdContext::with_sse41().is_some() {
            assert!(matches!(context.backend, super::Backend::Sse4_1));
        } else if SimdContext::with_sse2().is_some() {
            assert!(matches!(context.backend, super::Backend::Sse2));
        } else {
            assert!(matches!(context.backend, super::Backend::ScalarFallback));
        }
    }

    #[cfg(all(feature = "avx512", any(target_arch = "x86", target_arch = "x86_64")))]
    #[test]
    fn simd_context_detects_avx512_backend() {
        let avx512 = crate::is_x86_feature_detected!("avx512f") && crate::is_x86_feature_detected!("avx512bw") && crate::is_x86_feature_detected!("avx512dq");
        assert_eq!(SimdContext::with_avx512().is_some(), avx512);
        if let Some(context) = SimdContext::with_avx512() {
            assert_eq!(context.dispatch(Answer), 42);
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn simd_context_dispatches_neon() {
        assert_eq!(SimdContext::with_neon().dispatch(Answer), 42);
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[test]
    fn simd_context_dispatches_wasm32() {
        assert_eq!(SimdContext::with_wasm32().dispatch(Answer), 42);
        assert!(matches!(SimdContext::new().backend, super::Backend::Wasm32));
    }

    #[cfg(all(target_arch = "wasm32", not(target_feature = "simd128")))]
    #[test]
    fn simd_context_falls_back_without_simd128() {
        assert!(matches!(SimdContext::new().backend, super::Backend::ScalarFallback));
    }
}
