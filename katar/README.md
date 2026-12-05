<div align="center">

# katar

[![Crates.io](https://img.shields.io/crates/v/katar.svg?style=flat-square&labelColor=white&color=white)](https://crates.io/crates/katar)
[![docs.rs](https://img.shields.io/docsrs/katar?style=flat-square&labelColor=white&color=white)](https://docs.rs/katar)
[![CI](https://img.shields.io/github/actions/workflow/status/maslenn1koff/katar/rust.yml?style=flat-square&labelColor=white&color=white)](https://github.com/maslenn1koff/katar/actions/workflows/rust.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-white?style=flat-square&labelColor=white)](https://github.com/maslenn1koff/katar/blob/main/LICENSE.md)
[![MSRV: 1.89](https://img.shields.io/badge/MSRV-1.89-white?style=flat-square&labelColor=white)](https://github.com/maslenn1koff/katar)

**Portable SIMD for Rust — write a kernel once, dispatch to the best instruction set at runtime.**

</div>

`katar` is a `no_std` SIMD library for Rust. It gives you a single generic
interface over SSE2, SSE4.1, AVX2 + FMA, AVX-512, NEON and WebAssembly SIMD,
plus a scalar fallback, and selects the fastest backend available on the current
CPU at runtime.

## Why katar?

- **Portable** — one implementation compiles for every backend. Lane counts come
  from associated constants such as `S::f32_lanes` and `S::b8_lanes`.
- **Fast** — backends run inside `#[target_feature]` trampolines, so intrinsics
  inline into your kernel and dispatch happens once per operation.
- **Safe by default** — only `load_unchecked_*` and `store_unchecked_*` are
  `unsafe`; checked loads/stores, masks, selects, comparisons and reductions are
  safe.
- **`no_std`** — no allocator and no dynamic allocation.
- **Complete** — floats and integers, FMA, reductions, shifts, saturating
  arithmetic, permutes, widening/narrowing and bit counting.

## Quick start

Add `katar` to your `Cargo.toml` (Rust 1.89+):

```toml
[dependencies]
katar = "0.1"
```

Then implement `SimdOp` for a type holding your data and dispatch it:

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

        let mut chunks = self.0.chunks_exact_mut(S::b8_lanes);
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
    println!("running on {}", context.backend());
}
```

`SimdOp` describes one operation, `SimdContext` chooses a backend when created
and dispatches to it, and `Simd` is the trait your kernel is generic over. See
[`examples`](https://github.com/maslenn1koff/katar/tree/main/katar/examples)
for complete `ascii` and `dot` programs.

## Backends

`SimdContext::new` picks the fastest usable backend on the current CPU:

| Backend | Target | `f32` lanes | `u8` lanes |
| --- | --- | ---: | ---: |
| AVX-512 / AVX-512EX | x86 / x86-64, `avx512` feature | 16 | 64 |
| AVX2 + FMA | x86 / x86-64 | 8 | 32 |
| SSE4.1 | x86 / x86-64 | 4 | 16 |
| SSE2 | x86 / x86-64 | 4 | 16 |
| NEON | AArch64 | 4 | 16 |
| WASM SIMD128 | wasm32 with `simd128` | 4 | 16 |
| Scalar fallback | any target | 4 | 16 |

Use the associated constants rather than these numbers in your code. AVX-512 is
opt-in via the `avx512` feature. On `wasm32`, the SIMD backend is enabled only
with `-Ctarget-feature=+simd128`; otherwise the scalar fallback is used.

## Benchmarks

Criterion benchmarks against [`pulp`](https://crates.io/crates/pulp) and
[`fearless_simd`](https://crates.io/crates/fearless_simd) for ASCII lowercasing
and a `f32` dot product:

```sh
cargo bench
```

![Katar benchmark results](https://raw.githubusercontent.com/maslenn1koff/katar/main/assets/benchmark.svg)

On an Intel Core i5-12600H (AVX2 + FMA), `katar` is on par with `pulp` and
`fearless_simd` for both kernels and slightly ahead for ASCII lowercase at most
sizes. Raw results are in
[`assets/raw_bench.txt`](https://github.com/maslenn1koff/katar/blob/main/assets/raw_bench.txt).

## License

Licensed under the [MIT License](https://github.com/maslenn1koff/katar/blob/main/LICENSE.md).
