# katar

[![Crates.io](https://img.shields.io/crates/v/katar.svg?style=flat-square&labelColor=white&color=white)](https://crates.io/crates/katar)
[![docs.rs](https://img.shields.io/docsrs/katar?style=flat-square&labelColor=white&color=white)](https://docs.rs/katar)
[![CI](https://img.shields.io/github/actions/workflow/status/maslenn1koff/katar/rust.yml?style=flat-square&labelColor=white&color=white)](https://github.com/maslenn1koff/katar/actions/workflow/rust.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-white?style=flat-square&labelColor=white&color=white)](LICENSE.md)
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

struct Dot<'a>(&'a [f32], &'a [f32]);

impl<'a> SimdOp for Dot<'a> {
    type Result = f32;

    #[inline(always)]
    fn call<S: Simd>(self, simd: S) -> Self::Result {
        assert_eq!(self.0.len(), self.1.len());

        let (x_head, x_tail) = chunks_simd_f32::<4, _>(&simd, self.0);
        let (y_head, y_tail) = chunks_simd_f32::<4, _>(&simd, self.1);
        let (small_x_head, x_tail) = chunks_simd_f32::<1, _>(&simd, x_tail);
        let (small_y_head, y_tail) = chunks_simd_f32::<1, _>(&simd, y_tail);

        let mut acc = [simd.splat_f32(0.0); 4];

        for (x, y) in x_head.zip(y_head) {
            acc[0] = simd.mul_add_f32(x[0], y[0], acc[0]);
            acc[1] = simd.mul_add_f32(x[1], y[1], acc[1]);
            acc[2] = simd.mul_add_f32(x[2], y[2], acc[2]);
            acc[3] = simd.mul_add_f32(x[3], y[3], acc[3]);
        }

        for (x, y) in small_x_head.zip(small_y_head) {
            acc[0] = simd.mul_add_f32(x[0], y[0], acc[0]);
        }

        acc[0] = simd.add_f32(acc[0], acc[1]);
        acc[1] = simd.add_f32(acc[2], acc[3]);
        acc[0] = simd.add_f32(acc[0], acc[1]);

        let mut product = simd.reduce_sum_f32(acc[0]);
        for (x, y) in x_tail.iter().zip(y_tail.iter()) {
            product += x * y;
        }

        product
    }
}

fn main() {
    let x = vec![1.0; 4096];
    let y = vec![2.0; 4096];

    let ctx = SimdContext::new();
    let product = ctx.dispatch(Dot(&x, &y));
    println!("dot product: {product}");
    println!("running on {:?}", ctx.backend());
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

Licensed under the [MIT License](LICENSE.md).
