# Contributing to katar

Thanks for your interest in contributing to `katar`! Contributions of bug
reports, fixes, tests, documentation, and performance improvements are welcome.

Before participating, please read the [Code of Conduct](CODE_OF_CONDUCT.md).

## Getting started

`katar` is a Rust crate located in the `katar/` directory. It requires Rust
1.89 or newer (edition 2024) with the `rustfmt` and `clippy` components. Run
development commands from that directory:

```sh
cd katar
cargo test
```

The crate is `no_std` and does not require dynamic allocation. Keep it that way:
`std` may only be used in tests and examples. All commands below are run from
the `katar/` directory unless stated otherwise.

## Before opening a pull request

Run the same checks used by CI:

```sh
cargo fmt --all -- --check
cargo check --workspace --all-targets --all-features
cargo clippy --workspace --all-targets --all-features
cargo test --workspace --all --all-features
cargo test --workspace --release --all --all-features
```

CI also builds the documentation with warnings denied and runs the doctests:

```sh
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features
cargo test --doc --workspace --all-features
```

CI treats compiler warnings as errors. To check locally with the same setting,
run the commands with `RUSTFLAGS="-D warnings"`.

The project targets Rust 1.89 or newer (edition 2024). CI checks compatibility
with Rust 1.89.0 separately, so avoid using newer language or library features.
The `no_std` build is verified for the following targets:

```sh
cargo build --release --target thumbv7em-none-eabihf --lib --all-features
cargo build --release --target wasm32-unknown-unknown --lib --all-features
```

The CI matrix covers x86_64 and i686 Linux, aarch64 Linux, aarch64 and x86_64
macOS, x86_64 Windows, `wasm32-wasip1`, and the `no_std` targets above. If you
can run the relevant target natively or through a configured runner, check it
explicitly, for example:

```sh
cargo test --target aarch64-unknown-linux-gnu --all --all-features
```

The default `cargo test` only exercises the backends supported by the host CPU.
Changes touching an architecture-specific backend should be validated on that
architecture, or at least checked with the corresponding target.

## Code and tests

- Keep changes focused and follow the existing Rust style. `katar/rustfmt.toml`
  configures formatting (`max_width = 180`).
- Public API changes should include clear rustdoc and, where useful, an example.
  Keep the crate-level documentation in `katar/src/lib.rs` and both READMEs
  (`README.md` and `katar/README.md`) accurate.
- Implement operations through the generic `traits::Simd` interface (`FloatSimd` +
  `IntegerSimd`) and use `MaskSimd` for per-lane masks. The same operation must
  compile and run on every backend: AVX-512 EX, AVX-512, AVX2 + FMA, SSE4.1,
  SSE2, NEON, WebAssembly SIMD, and the scalar fallback. AVX-512 is behind the
  `avx512` feature, so code must also build without that feature.
- Use helpers such as `utils::chunks_simd_f32` and `utils::chunks_simd_f64` to
  split slices into complete SIMD vectors and a scalar tail. Do not assume a
  fixed vector width: lane counts depend on the backend and are available
  through the `S::*_lanes` associated constants.
- Mark `SimdOp::call` implementations and their small helper functions with
  `#[inline(always)]`. Without inlining, backend intrinsics cannot propagate
  into the target-feature function and the operation can become tens of times
  slower.
- Put loops inside `SimdOp::call` so dispatch happens once per operation, and
  reuse a `SimdContext` instead of constructing one inside a loop.
- Add or update tests for behavioral changes. Backend tests live in
  `katar/src/backend/tests.rs`; dispatch and utility tests live in
  `katar/src/lib.rs` and `katar/src/utils.rs`. Account for backend-dependent
  floating-point rounding in reductions and fused multiply-add operations;
  compare floating-point results with an appropriate tolerance rather than
  assuming bit-for-bit equality. Note that `mul_add` may map to a fused or
  non-fused operation depending on the backend.
- Keep architecture-specific operations behind the existing backend structure
  in `katar/src/backend/` and keep the feature detection in `SimdContext::new`
  and the `with_*` constructors consistent with the target features used by each
  implementation. The wasm32 backend is enabled only when the `simd128` target
  feature is set.
- Keep the public API safe. Checked load and store methods must validate slice
  lengths. Unchecked load and store primitives, including masked and raw-pointer
  variants, are `unsafe` and must document their requirements.
- If you report performance changes, include the CPU model, the selected
  backend (`SimdContext::backend`), and before/after measurements.

## Examples

Examples live in `katar/examples/` and should keep working:

```sh
cargo run --example dot
cargo run --example ascii
```

## Documentation

- Crate-level documentation lives in `katar/src/lib.rs`. Build it with
  `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features`.
- `README.md` is the repository overview; `katar/README.md` is the crate README
  published to crates.io. Keep both in sync with the code and `Cargo.toml`.

## Pull requests

Please open a pull request against `main` with a concise description of the
change, its motivation, and the checks you ran. Include relevant test results
and call out any public API, `no_std`, or floating-point behavior changes.

## Publishing

`katar` is published from the `katar/` directory. Before publishing:

1. Check package metadata in `katar/Cargo.toml` (version, description, license,
   readme, repository) and update the `katar = "..."` snippet in both READMEs.
2. Run the full check suite above and commit the version bump.
3. Verify the package and publish:

   ```sh
   cargo package
   cargo publish --dry-run
   git tag v0.1.0
   git push origin v0.1.0
   cargo publish
   ```

Docs.rs should build the crate with all features enabled so the `avx512`
backend is included. Keep `[package.metadata.docs.rs]` configured with
`all-features = true` when that metadata is present.
