PYTHON ?= python3
THREADS ?= 24
OUT := runs
BENCH := $(PYTHON) -m benchmarks.llama
MEASURE := $(BENCH).run --threads $(THREADS)
SUMMARIZE := $(BENCH).summarize
export CUDA_VISIBLE_DEVICES :=
export HIP_VISIBLE_DEVICES :=
export PATH := $(HOME)/.cargo/bin:$(PATH)

.DEFAULT_GOAL := help
.NOTPARALLEL:
.PHONY: help test demo proof build build-llama build-hash matrix replay access compare plots

help:
	@echo "Python 3.11+   |   pip install -e '.[test,bench]'"
	@echo "For proofs install Rust, the RISC Zero Rust toolchain and r0vm 3.1.0."
	@echo "make test        Run tests. Proof tests need built binaries or fresh runs."
	@echo "make demo        Generate a local example and check the response."
	@echo "make proof       Prove and verify the static policy after make demo."
	@echo "make build       Build the proof host, model checkers and hash benchmark."
	@echo "make matrix      Prove and verify the six model profiles on CPU."
	@echo "make replay      Measure exact-length reuse after make matrix."
	@echo "make access      Measure client checks after make matrix."
	@echo "make compare     Prove and verify the comparison graphs."
	@echo "make plots       Plot freshly generated summaries after make matrix."
	@echo "Use a fresh output directory for each run. Keep runs/ private."

test:
	$(PYTHON) -m pytest

demo:
	$(PYTHON) -m zktee demo --out $(OUT)/demo
	$(PYTHON) -m zktee verify $(OUT)/demo

proof:
	bash scripts/build_zk.sh
	$(PYTHON) -m zktee zk-prove --package $(OUT)/demo/private --policy examples/policy.json --out $(OUT)/zk-proof
	$(PYTHON) -m zktee zk-verify --proof $(OUT)/zk-proof --policy examples/policy.json --commitment "$$($(PYTHON) -c 'import json; print(json.load(open("$(OUT)/demo/client/pins.json"))["commitment"])')"

build: build-llama build-hash
	bash scripts/build_zk.sh

build-llama:
	bash scripts/build_llama.sh

build-hash:
	RISC0_BUILD_LOCKED=1 CARGO_TARGET_DIR="$(CURDIR)/zk/target" cargo build --locked --release --manifest-path benchmarks/image-hash/Cargo.toml -p zktee-hashbench

matrix: build-llama
	$(MEASURE) --out $(OUT)/optimized
	$(SUMMARIZE) $(OUT)/optimized
	$(MEASURE) --published-large --out $(OUT)/published
	$(SUMMARIZE) --published-large $(OUT)/published
	$(MEASURE) --ling --out $(OUT)/ling
	$(SUMMARIZE) --ling $(OUT)/ling
	$(BENCH).amortize --context-budget

replay: build-llama
	$(MEASURE) --trace-probe --reuse-from $(OUT)/optimized --repetitions 1 --out $(OUT)/trace
	$(BENCH).replay $(OUT)/trace --out $(OUT)/trace

access: build-llama
	$(BENCH).access $(OUT)/optimized --out $(OUT)/access

compare: build-llama
	$(PYTHON) -m benchmarks.comparison.run --threads $(THREADS) --out $(OUT)/comparison
	$(PYTHON) -m benchmarks.comparison.summarize $(OUT)/comparison
	$(PYTHON) -m benchmarks.comparison.run --threads $(THREADS) --short-inputs --out $(OUT)/short
	$(PYTHON) -m benchmarks.comparison.summarize $(OUT)/short

plots:
	$(BENCH).amortize --context-budget --plot
	$(BENCH).plot $(OUT)/optimized
	$(BENCH).plot_scaling
