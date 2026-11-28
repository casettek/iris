# Development

The repo is a Cargo workspace for host/support crates plus Raster stage crates. Use the root commands for ordinary development and per-stage Raster commands when changing verifiable programs.

## Workspace Commands

```bash
cargo check --workspace
cargo test --workspace
cargo test -p inference-generation
cargo test -p procedure-pipeline
cargo test -p inference-manifest -p procedure-definition -p blockchain-rules
cargo test -p iwebs-cli
```

Equivalent shortcuts:

```bash
just test-workspace
just test-native
just test-pipeline
just test-artifacts
just test-cli
just test-parity
```

`just test-parity` is the complete release-mode three-path regression gate. It
retains logs and reports under `target/parity/`; see the
[parity workflow](../workflows/test-parity.md) for prerequisites and exact checks.

Those are the pieces. What to run for a change is one of three tiers:

```bash
just test-fast      # unit tests, the stage schema check, every Raster.lock
just test-full      # fast, the parity gate, every stage program through authenticated Raster
just test-release   # full, the ignored tests (guests, a fault proof), the real-model check
```

[Testing](../workflows/testing.md) says what a pass of each check means, what
none of them covers, and how to update the real-model reference.

## The Raster Checkout

Every crate here that uses Raster takes it by path from the checkout beside this repository (`../raster`). `RASTER_REVISION`, at the root, names the commit of Raster this repository is built on, and `scripts/check-raster.sh` says whether the checkout is that commit with no changed file. The fast tier runs it first.

To follow Raster to another commit, change `RASTER_REVISION` in the same commit as what the change needs here: a re-lock, and the proof programs' new ids if they moved. `cargo raster` is installed from that checkout (`scripts/build-linux-cuda.sh`), and the check does not read which commit the installed command was built from, so install it again after moving the checkout.

## Raster Stage Checks

Any change to a Raster tile, sequence, stage input type, fixture, or `Raster.toml` needs the Raster check ladder appropriate to that change. At minimum, keep no-std posture intact:

```bash
cargo check --manifest-path raster-stages/<stage>/Cargo.toml --no-default-features
just stage-check <stage>
```

When a stage's verifiable behavior changes, rebuild and verify the Raster program identity deliberately:

```bash
cd raster-stages/<stage>
cargo raster cfs
cargo raster build --backend risc0
cargo raster program --verify
```

Do not hand-edit `Raster.lock`. Commit lock updates only when they are an expected consequence of a stage behavior or interface change, or of a Raster or guest compiler update.

A lock also goes stale without a stage edit. Since Raster's path-independent guest builds (version 14 here) a tile's image id depends on the stage's sources, the local crates it reaches, this repository's `Cargo.lock`, the Raster checkout's sources, the position of that checkout relative to this one (`../raster`) and the RISC Zero Rust toolchain; it no longer depends on where the two checkouts live or what their folders are called. The lock records the toolchain and a digest of those inputs, and `cargo raster run --commit` and `pipeline run` refuse a stale lock before they run anything. After updating Raster, reinstall its CLI and re-lock every stage (`just build-raster-stages`).

The ladder does not show a value that no proof pins. A literal passed to a tile, sequence or recur is one (`{"Native": "Inline"}` in `target/raster/cfs.json`, outside the slot of an output a recur creates), and so is a recur `state = …` seed that is a `select!` into a larger value. Return the constant or the seed from a tile and pass the whole result. `cargo test -p iwebs-cli --lib stage_bindings` reads every stage's schema and fails on either; the parity gate runs the same check first.

## GPU Kernels

The `gpu-kernels` feature moves the layer's `Q8_0` matrix products to an NVIDIA
GPU with results identical to the CPU's (see
[numerics](numerics.md#q8_0-products-on-a-gpu)). It is separate from `cuda`,
which accelerates RISC Zero proving. Building it needs the CUDA toolkit; the
runtime is linked statically, so running needs only the NVIDIA driver.

```bash
export CUDA_HOME=/usr/local/cuda-13.3 NVCC_CCBIN=/usr/bin/g++-13
cargo build --release -p iwebs-cli --bin iwebs --features gpu-kernels
cargo test -p inference-kernels --features gpu-kernels
```

`CUDA_HOME` defaults to `/usr/local/cuda` and `NVCC_CCBIN` to `g++`. Both builds
write `target/release/iwebs`; a build without the feature restores the CPU-only
binary.

| Variable | Effect |
| --- | --- |
| `IWEBS_GPU_KERNELS=off` | Keep every product on the CPU. |
| `IWEBS_GPU_MIN_WORK` | Smallest product, in multiplications, sent to the GPU. Default `2^28`; `0` sends every `Q8_0` layer product, which is how tests and `test-parity` exercise the GPU on small models. |
| `IWEBS_GPU_WEIGHT_BYTES` | Weights kept on the device before the least recently used matrix is dropped. Default 4 GiB. |

The first product on the device prints `iwebs: running Q8_0 layer products on the
GPU` to stderr. To check a change to the GPU path, compare `checkpoints.txt` of
the same claim built with and without the feature, then run the gate with the
GPU forced on:

```bash
IWEBS_GPU_MIN_WORK=0 cargo run --release --locked -p iwebs-cli --features gpu-kernels -- test parity --skip-challenges
```

## Lower-Level Surfaces

The workflow CLI is the primary API. These lower-level commands remain useful for debugging:

```bash
cargo run -p procedure-pipeline -- pipeline run
cargo raster pipeline run --no-auth --show-output
cargo raster show target/raster/pipelines-no-auth/latest/check_c0/output.bin
```

`target/`, `*.rastered`, and `*.rindex` are generated artifacts. A pipeline manifest comes from `model import` (the model's segment) and `claim build` (the run's `Raster.toml` and `Raster.inputs.toml`, under `target/iwebs/runs/<run>/`); run the commands above from that directory or pass it as the manifest. Raster runs a pipeline it has pinned, so run `cargo raster pipeline lock` there first.
