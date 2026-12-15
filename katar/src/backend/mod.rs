pub mod fallback;

#[cfg(target_arch = "wasm32")]
pub mod wasm32;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub mod x86;

#[cfg(target_arch = "aarch64")]
pub mod aarch64;

pub mod trampoline;

#[cfg(test)]
mod tests;
