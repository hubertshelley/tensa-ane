.PHONY: build lint test bench bench-concurrent serve

ANE_MODEL ?= $(firstword $(wildcard $(HOME)/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-oQ4e-mtp/snapshots/*))
BENCH_FLAGS ?=
SERVE_FLAGS ?=

build:
	cargo build --release --workspace

lint:
	cargo clippy --workspace --all-targets -- -D warnings

test:
	cargo test --workspace

bench:
	@test -f "$(ANE_MODEL)/config.json" || (echo 'Set ANE_MODEL to the local Qwen4-35B-A3B checkpoint directory'; exit 1)
	TENSA_PLE_DISK=1 cargo run --release -p tensa-ane-cli -- bench "$(ANE_MODEL)" $(BENCH_FLAGS)

bench-concurrent:
	@test -f "$(ANE_MODEL)/config.json" || (echo 'Set ANE_MODEL to the local Qwen4-35B-A3B checkpoint directory'; exit 1)
	TENSA_PLE_DISK=1 cargo run --release -p tensa-ane-cli -- bench-concurrent "$(ANE_MODEL)" $(BENCH_FLAGS)

serve:
	@test -f "$(ANE_MODEL)/config.json" || (echo 'Set ANE_MODEL to the local Qwen4-35B-A3B checkpoint directory'; exit 1)
	TENSA_PLE_DISK=1 cargo run --release -p tensa-ane-cli -- serve "$(ANE_MODEL)" $(SERVE_FLAGS)
