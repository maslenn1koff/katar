# katar

[![Crates.io](https://img.shields.io/crates/v/katar.svg?style=flat-square&labelColor=white&color=white)](https://crates.io/crates/katar)
[![docs.rs](https://img.shields.io/docsrs/katar?style=flat-square&labelColor=white&color=white)](https://docs.rs/katar)
[![CI](https://img.shields.io/github/actions/workflow/status/maslenn1koff/katar/rust.yml?style=flat-square&labelColor=white&color=white)](https://github.com/maslenn1koff/katar/actions/workflow/rust.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-white?style=flat-square&labelColor=white&color=white)](https://github.com/maslenn1koff/katar/blob/main/LICENSE.md)
[![MSRV: 1.89](https://img.shields.io/badge/MSRV-1.89-white?style=flat-square&labelColor=white&color=white)](https://github.com/maslenn1koff/katar)

`katar` is a `no_std` SIMD library for Rust. It provides a generic interface
over SSE2, SSE4.1, AVX2 + FMA, AVX-512, NEON and WebAssembly SIMD, with a
scalar fallback. The best backend for the current CPU is selected at runtime.

Requires Rust 1.89 or newer. Documentation is available at https://docs.rs/katar.

## Usage

Add `katar` to `Cargo.toml`:

```toml
[dependencies]
katar = "0.1"
```

Implement `SimdOp` for a type that holds the input data, then dispatch it
through `SimdContext`:

```rust
use katar::prelude::*;

struct AsciiLowerCase<'a>(&'a mut [u8]);

impl SimdOp for AsciiLowerCase<'_> {
    type Result = ();

    #[inline(always)]
    fn call<S: Simd>(self, simd: S) {
        let case_bit = simd.splat_u8(0x20);
        let lower_bound = simd.splat_u8(b'a');
        let range = simd.splat_u8(26);

        let mut chunks = self.0.chunks_exact_mut(S::i8_lanes);
        for chunk in &mut chunks {
            let x = unsafe { simd.load_unchecked_u8(chunk) };
            let x_conv = simd.bitor_u8(x, case_bit);
            let mask = simd.lt_u8(simd.sub_u8(x_conv, lower_bound), range);
            let result = simd.select_u8(mask, x_conv, x);
            unsafe { simd.store_unchecked_u8(chunk, result) };
        }

        for byte in chunks.into_remainder() {
            if byte.is_ascii_uppercase() {
                *byte |= 0x20;
            }
        }
    }
}

fn main() {
    let mut data = *b"HELLo WoRlD!!! 123";
    let context = SimdContext::new();

    context.dispatch(AsciiLowerCase(&mut data));

    assert_eq!(&data, b"hello world!!! 123");
    println!("running on {:?}", context.backend());
}
```

## Design

`SimdOp` describes one operation and `SimdContext` chooses a backend and
dispatches to it. `Simd` is the trait implemented by all backends, so a kernel
generic over `Simd` is compiled for each one. Vector width is exposed through
associated constants such as `S::f32_lanes` and `S::i8_lanes`. The `utils`
module contains chunk helpers such as `chunks_simd_f32`.

Backend code runs inside `#[target_feature]` trampolines, so dispatch happens
once per operation. Checked load and store methods validate slice lengths.
Masks, selects, comparisons and reductions are safe. Unchecked load and store
methods, including masked and raw-pointer variants, are `unsafe` and document
their requirements. The crate does not use `std` or an allocator.

Supported backends:

- x86/x86-64: SSE2, SSE4.1, AVX2 + FMA, AVX-512 with the `avx512` feature
- AArch64: NEON
- wasm32: SIMD128
- Scalar fallback on other targets

See `examples/ascii.rs` and `examples/dot.rs` for complete programs.

## License

Licensed under the [MIT License](https://github.com/maslenn1koff/katar/blob/main/LICENSE.md).
