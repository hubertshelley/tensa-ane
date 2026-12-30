# tensa-ane

Standalone out-of-tree Apple Silicon Direct ANE (`_ANEInMemoryModel`) + zero-copy `IOSurface` <-> `MTLBuffer NoCopy` prefill accelerator and Plan B dual-lane server for [`tensa`](https://github.com/tyrchen/tensa) (`Qwen4-35B-A3B`), built strictly against upstream `tensa` `v0.18.0` (`PrefillAcceleratorFactory` / `PrefillAccelerator` / `Qwen4PrefillContext` and `TensaHost` / `ModelAdapter` / `ChatBackend`) without forking `tensa`.

## Architecture (Plan B Dual-Lane Serving)

`tensa-ane serve` separates heavy long-prompt prefills from interactive low-latency GPU workloads across two dedicated worker threads sharing one resident `Arc<Qwen4Model<MetalContext>>`:

- **1 ANE High-Speed Lane (`ane-fast-lane`, FIFO queue)**: Routes long prompts whose aligned `S=1024` prefix reaches `--ane-threshold` (default `2048` tokens). Runs 100% pure `S=1024` ANE+Metal super-windows (`~1,030–1,141 tok/s` on M2 Max, `2.15×` native Metal) via `model.prefill_only(...)`, leaving `ModelCache` + Lightning MTP `K=3` state 100% aligned, then hands off the primed cache and `1..=1024` tail tokens directly to the GPU lane. Heavy prefills queue FIFO on ANE instead of spilling onto GPU so two 4K prefills never thrash unified memory bandwidth.
- **N GPU Regular Lanes (`gpu-regular-lane`, continuous batching)**: Immediately executes short prompts (`< 2048` tokens), ANE handoff tails, and streaming decodes in parallel with active ANE prefills, holding `AneLaneTelemetry::ple_staging_gate()` strictly around Layer-1 Disk PLE (`~4 ms/chunk`) when `TENSA_PLE_DISK=1` is enabled and batching `>= 2` decode-ready sessions via `Qwen4Model::step_batched_decode`.
- **Non-blocking `try_lock()` fallback**: Inside `tensa-qwen4-ane`, concurrent `prefill_window` callers immediately receive `Ok(0)` (falling back to native GPU without blocking) if the ANE hardware lane is already busy.

## Crates

- `crates/ane` (`tensa-ane`): Direct `AppleNeuralEngine.framework` wrapper (hardened with `@try/@catch`, `respondsToSelector:` guards, strict hex validation, `lstat`/`O_NOFOLLOW`, and per-hex `flock` staging), pure-Rust MIL 1.3 builder, and zero-copy `IOSurface` <-> `MTLBuffer` bridge.
- `crates/qwen4-ane` (`tensa-qwen4-ane`): `#![forbid(unsafe_code)]` 40-layer Qwen4 `PrefillAccelerator` implementation using a disjoint `S=1024` `Scratch`, 3-slot zero-bubble cross-layer ping-pong, hazard-free 2-unit cooperative budget mode, non-blocking `try_lock()` GPU fallback, and `AneLaneTelemetry`.
- `apps/cli` (`tensa-ane`): Standalone binary offering:
  - `tensa-ane serve`: Full OpenAI (`/v1/chat/completions`, `/v1/completions`) + Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) + Tensa Studio server with Plan B dual-lane scheduling (default; pass `--dual-lane=false` for single-actor builtin comparison), live `GET /studio/ext/ane/metrics`, and the auto-refreshing `/studio/ext/ane` Studio monitor panel.
  - `tensa-ane bench`: 40-layer prefill throughput, cooperative `StreamSession` budget sweep, and parity verification.
  - `tensa-ane bench-concurrent`: Real M-series hardware benchmark for ANE 4K prefill parallel with GPU decode, GPU short prompt, and dual-4K fallback contention.

## Usage

```bash
# Lint & test
make lint
make test

# Build release binary
make build

# Run 4K/8K prefill + StreamSession budget=4 vs budget=8 benchmark
make bench BENCH_FLAGS="--lengths 4096,8192 --runs 2 --session-budgets 4,8"

# Run Plan B dual-lane hardware concurrency benchmark
make bench-concurrent

# Launch Plan B dual-lane OpenAI + Anthropic + Tensa Studio server
make serve SERVE_FLAGS="--bind 127.0.0.1:8080 --tokenizer /path/to/tokenizer.json"
```
