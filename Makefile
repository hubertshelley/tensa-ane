.PHONY: build lint test bench bench-concurrent serve serve-llada3 llada3-smoke llada3-bench

ANE_MODEL ?= $(firstword $(wildcard $(HOME)/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-oQ4e-mtp/snapshots/*))
LLADA3_MODEL ?= $(firstword $(wildcard $(HOME)/.cache/modelscope/hub/models/inclusionAI/LLaDA3.0-Live $(HOME)/.cache/modelscope/hub/inclusionAI/LLaDA3.0-Live $(HOME)/.cache/huggingface/hub/models--inclusionAI--LLaDA3.0-Live/snapshots/*))
STUDIO_DIR ?= $(firstword $(wildcard $(HOME)/.cache/tensa-ane/studio-dist))
STUDIO_ARG := $(if $(STUDIO_DIR),--studio-dir "$(STUDIO_DIR)",)
BENCH_FLAGS ?=
SERVE_FLAGS ?=
LLADA3_FLAGS ?=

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
	TENSA_PLE_DISK=1 cargo run --release -p tensa-ane-cli -- serve "$(ANE_MODEL)" $(STUDIO_ARG) $(SERVE_FLAGS)

serve-llada3:
	@test -f "$(LLADA3_MODEL)/thinker/config.json" || (echo 'Set LLADA3_MODEL to the local inclusionAI/LLaDA3.0-Live snapshot directory'; exit 1)
	cargo run --release -p tensa-ane-cli -- serve "$(LLADA3_MODEL)" $(STUDIO_ARG) $(SERVE_FLAGS)

llada3-smoke:
	cargo run --release -p tensa-ane-cli -- llada3 --synthetic tiny --chunks 4 $(LLADA3_FLAGS)

llada3-bench:
	cargo run --release -p tensa-ane-cli -- llada3 --synthetic canonical --precision q4 --chunks 4 $(LLADA3_FLAGS)
