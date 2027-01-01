# tensa-ane

Standalone out-of-tree Apple Silicon Direct ANE (`_ANEInMemoryModel`) + zero-copy `IOSurface` <-> `MTLBuffer NoCopy` prefill accelerator, Plan B dual-lane server (`Qwen4-35B-A3B`), and native full-duplex `inclusionAI/LLaDA3.0-Live` speech-to-speech host for [`tensa`](https://github.com/tyrchen/tensa), built strictly against published upstream `tensa` crates (`tensa-core` `0.21.1`, `tensa-runtime`/`tensa-server` `0.21.0`, `tensa-metal`/`tensa-qwen4`/`tensa-qwen4-backend`/`tensa-server-builtins`/`tensa-studio` `0.20.2`, `tensa-llada3-live` `0.20.0`) without forking `tensa`.

## Architecture (Plan B Dual-Lane Serving)

`tensa-ane serve` separates heavy long-prompt prefills from interactive low-latency GPU workloads across two dedicated worker threads sharing one resident `Arc<Qwen4Model<MetalContext>>`:

- **1 ANE High-Speed Lane (`ane-fast-lane`, FIFO queue)**: Routes long prompts whose aligned `S=1024` prefix reaches `--ane-threshold` (default `2048` tokens). Runs 100% pure `S=1024` ANE+Metal super-windows (`~1,162–1,167 tok/s` at 4K, `~1,025 tok/s` at 8K on M2 Max) via `model.prefill_only(...)`, leaving `ModelCache` + Lightning MTP `K=3` state 100% aligned, then hands off the primed cache and `1..=1024` tail tokens directly to the GPU lane. Heavy prefills queue FIFO on ANE instead of spilling onto GPU so two 4K prefills never thrash unified memory bandwidth.
- **N GPU Regular Lanes (`gpu-regular-lane`, continuous batching)**: Immediately executes short prompts (`< 2048` tokens), ANE handoff tails, and streaming decodes in parallel with active ANE prefills — now powered by upstream `tensa-qwen4` `0.20.1` lossless Metal 3 decode & wide-GPU launch optimizations (`gdn_step_norm_gated_solo`, wide-GPU router matvec, `grouped_moe_min_s=17`, and Layer-0 ∥ Layer-1 Disk PLE overlap, reaching `97.9 tok/s` solo and `94.8 tok/s` concurrent with 4K ANE prefill on M2 Max) — holding `AneLaneTelemetry::ple_staging_gate()` strictly around Layer-1 Disk PLE (`~4 ms/chunk`) when `TENSA_PLE_DISK=1` is enabled and batching `>= 2` decode-ready sessions via `Qwen4Model::step_batched_decode`.
- **Single-Actor Zero-Bubble Mode (`--dual-lane=false`)**: Implements `PrefillAccelerator::preferred_solo_window_chunks() = 8` (`4,096` tokens) so upstream `tensa-server-builtins::Qwen4` automatically unlocks the 3-slot zero-bubble ANE pipeline when solo and yields at `budget=1` whenever peer sessions arrive, with zero redundant QSA barriers.
- **Unified Memory Protection & Instant Lazy Boot**:
  - Integrates `tensa-core` `0.21.0` `MemoryPolicy`, macOS live `MemoryTelemetry`, and `CrossProcessMemoryGuard` reservations: automatically skips ANE under macOS memory pressure (`warning`/`critical`), dynamically steps `auto` down from `fp16` (`~4.1 GiB`) to `int8` (`~2.3 GiB`) under tight headroom, reports accurate GPU+ANE resident bytes to `tensa-runtime`, and displays live memory telemetry in `/studio/ext/ane` and `/health`.
  - Defers `tokenizer.json` and `llguidance` `TokTrie` initialization until first request (`spawn_blocking`), matching upstream `tensa serve`'s zero-overhead boot.
  - Exposes a local UDS listener (`~/.tensa/daemon.sock` by default; override with `--uds` or disable with `--no-uds`) for zero-port `tensa` CLI discovery and blocks accidental duplicate 20+ GiB servers unless `--allow-multiple` is passed.
- **Non-blocking `try_lock()` fallback**: Inside `tensa-qwen4-ane`, concurrent `prefill_window` callers immediately receive `Ok(0)` (falling back to native GPU without blocking) if the ANE hardware lane is already busy.

## Crates

- `crates/ane` (`tensa-ane`): Direct `AppleNeuralEngine.framework` wrapper (hardened with `@try/@catch`, `respondsToSelector:` guards, strict hex validation, `lstat`/`O_NOFOLLOW`, and per-hex `flock` staging), pure-Rust MIL 1.3 builder, and zero-copy `IOSurface` <-> `MTLBuffer` bridge.
- `crates/qwen4-ane` (`tensa-qwen4-ane`): `#![forbid(unsafe_code)]` 40-layer Qwen4 `PrefillAccelerator` implementation using a disjoint `S=1024` `Scratch`, 3-slot zero-bubble cross-layer ping-pong, `preferred_solo_window_chunks() = 8`, unified memory guard with dynamic `fp16 -> int8` step-down, non-blocking `try_lock()` GPU fallback, and `AneLaneTelemetry`.
- `apps/cli` (`tensa-ane`): Standalone binary offering:
  - `tensa-ane serve`: Full OpenAI (`/v1/chat/completions`, `/v1/completions`) + Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) + Full-Duplex `LLaDA3.0-Live` (`WS /v1/realtime/llada3`, `POST /v1/realtime/llada3/chunk`, `POST /v1/realtime/llada3/wav`) + Tensa Studio server. Pass a Qwen4 directory for Plan B dual-lane ANE+Metal serving, an `inclusionAI/LLaDA3.0-Live` directory (auto-detected via `thinker/config.json` + `talker/config.json`, supporting both ModelScope and Hugging Face local caches), or both (`<qwen4_dir> --llada3-dir <llada3_dir>`) to co-host under one unified memory manager. Includes extended 32K WS context (`--llada3-max-seq 32768`), zero-cost **Idle Silence Pause** (`--llada3-idle-pause`, 0 tok/s & 0% GPU while silent after 8 clean chunks), and **Seamless Rolling Session Rollover** (`--llada3-rollover-seq 6500`) for infinite low-latency calls. Ships built-in browser workbenches at `/studio/ext/ane` and `/studio/ext/llada3` (with Safari-hardened `Worklet4K` 16 kHz capture, adaptive noise gate, wall-clock echo guard, 24 kHz barge-in playback, and WAV testing) plus `--studio-dir` for full Tensa Studio bundles.
  - `tensa-ane llada3`: Direct CLI runner and Apple Silicon Metal profiler for `inclusionAI/LLaDA3.0-Live` checkpoints (`--input-wav`, `--output-wav`, `--precision mixed|q4|bf16`, `--mode ar|self-spec`) and deterministic synthetic hardware benchmarks (`--synthetic tiny|canonical`).
  - `tensa-ane bench`: 40-layer Qwen4 prefill throughput, cooperative `StreamSession` budget sweep, and parity verification.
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

# Launch standalone LLaDA3.0-Live full-duplex voice server + built-in Web UI (http://127.0.0.1:8080)
make serve-llada3 LLADA3_MODEL=/path/to/LLaDA3.0-Live SERVE_FLAGS="--bind 127.0.0.1:8080 --llada3-precision mixed"

# Co-host Plan B Dual-Lane ANE Qwen4 + LLaDA3.0-Live in one unified server
make serve SERVE_FLAGS="--bind 127.0.0.1:8080 --llada3-dir /path/to/LLaDA3.0-Live"

# Run LLaDA3.0-Live Metal smoke test or canonical 8B synthetic latency profile (zero weights required)
make llada3-smoke
make llada3-bench
```
