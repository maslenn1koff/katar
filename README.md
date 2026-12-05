<div align="center">

# katar

[![Crates.io](https://img.shields.io/crates/v/katar.svg?style=flat-square&labelColor=white&color=white)](https://crates.io/crates/katar)
[![docs.rs](https://img.shields.io/docsrs/katar?style=flat-square&labelColor=white&color=white)](https://docs.rs/katar)
[![CI](https://img.shields.io/github/actions/workflow/status/maslenn1koff/katar/rust.yml?style=flat-square&labelColor=white&color=white)](https://github.com/maslenn1koff/katar/actions/workflows/rust.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-white?style=flat-square&labelColor=white)](LICENSE.md)
[![MSRV: 1.89](https://img.shields.io/badge/MSRV-1.89-white?style=flat-square&labelColor=white)](https://github.com/maslenn1koff/katar)

**Portable SIMD for Rust — write a kernel once, dispatch to the best instruction set at runtime.**

</div>

`katar` is a portable SIMD library for Rust. It gives you a single generic
interface over SSE2, SSE4.1, AVX2 + FMA, AVX-512, NEON and WebAssembly SIMD,
plus a scalar fallback, and automatically selects the best available SIMD
backend at runtime.

## Why katar?

- **Portable** — one implementation compiles for every backend. Lane counts come
  from associated constants such as `S::f32_lanes` and `S::b8_lanes`, so nothing
  is hard-coded to a particular vector width.
- **Fast** — backend code runs inside `#[target_feature]` trampolines, so
  intrinsics inline into your kernel and runtime dispatch is performed once per
  kernel invocation.
- **Safe by default** — only `load_unchecked_*` and `store_unchecked_*` are
  `unsafe`. The checked `load_*` / `store_*` variants validate lengths, and
  masks, selects, comparisons, reductions and conversions are all safe.
- **`no_std`** — no allocator, no `std`, no dynamic allocation.
- **Batteries included** — floats and integers, masks, arithmetic, FMA,
  comparisons, reductions, shifts, saturating arithmetic, permutes, widening,
  narrowing and bit counting, plus slice-chunking helpers.

## Quick start

Add `katar` to your `Cargo.toml`:

```toml
[dependencies]
katar = "0.1"
```

Then implement `SimdOp` for a type holding your data and dispatch it:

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
    println!("dot product: {product}")
}
```

## Benchmarks

`katar` is benchmarked against [`pulp`](https://crates.io/crates/pulp) and
[`fearless_simd`](https://crates.io/crates/fearless_simd) on two kernels:
ASCII lowercasing over byte slices and a dot product over `f32` slices. The
benchmarks live in [`katar/benches`](katar/benches) and use Criterion.

![Katar benchmark results](assets/benchmark.svg)

## License

Licensed under the [MIT License](LICENSE.md).
