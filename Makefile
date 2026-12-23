SHELL := /bin/bash
JOBS ?= 4
QUAL_OUT ?= runs/qualification
NPU_BUILD ?= $(CURDIR)/build
NPU_PYTHON ?= $(CURDIR)/.venv/bin/python
NPU_MESHSIM ?= $(CURDIR)/.local/bin/meshsim
export NPU_BUILD NPU_PYTHON NPU_MESHSIM
export PYTHONDONTWRITEBYTECODE := 1
export PATH := $(dir $(NPU_PYTHON)):$(CURDIR)/.local/tools/icarus-verilog/13.0/bin:$(CURDIR)/.local/tools/verilator/5.054/bin:$(PATH)

.PHONY: build setup k16 test demo rtl tensor local-sta mixed-array panel isa-gemm operators distributed stream network qualification
build:
	@test -x "$(NPU_PYTHON)" || { echo "Run make setup first or set NPU_PYTHON."; exit 1; }
	cmake -S . -B "$(NPU_BUILD)" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DPython3_EXECUTABLE="$(NPU_PYTHON)"
	cmake --build "$(NPU_BUILD)" --parallel $(JOBS)

# Minimal first program, isolated from the Python toolchain and CTest.
k16:
	cmake -S . -B "$(NPU_BUILD)-k16" -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release
	cmake --build "$(NPU_BUILD)-k16" --parallel $(JOBS)
	NPU_BUILD="$(NPU_BUILD)-k16" python3 -E -S -B -m npu.examples.k16

setup:
	@test -x .venv/bin/python || uv venv --python 3.11 .venv
	uv pip install --python .venv/bin/python -r requirements.lock

test: build
	ctest --test-dir "$(NPU_BUILD)" --output-on-failure

demo: build
	@mkdir -p runs
	@set -e; out=$$(mktemp -d runs/demo.XXXXXXXX); \
	"$(NPU_PYTHON)" -m npu.demo "$$out/block" --model block --dtype bf16; \
	echo "$$out/block/summary.json"

rtl: build
	@mkdir -p runs
	@set -e; out=$$(mktemp -d runs/rtl.XXXXXXXX); \
	"$(NPU_PYTHON)" npu/tile/check.py "$$out/array" --cores 16; \
	echo "$$out/array/summary.json"

tensor: build
	@mkdir -p runs
	@set -e; out=$$(mktemp -d runs/tensor.XXXXXXXX); \
	echo "$$out"; \
	"$(NPU_PYTHON)" -m npu.tile.tensor_check "$$out/verify"

# Local predictive probes only. Override STA for a separate OpenSTA build.
STA ?= runs/elastic/OpenSTA/app/sta
local-sta:
	@mkdir -p runs
	@set -e; out=$$(mktemp -d runs/local-sta.XXXXXXXX); \
	echo "$$out"; \
	"$(NPU_PYTHON)" -m npu.panel.bounds "$$out/bounds"; \
	"$(NPU_PYTHON)" -m npu.experiments.control_sta "$$out/control" "$(STA)"; \
	"$(NPU_PYTHON)" -m npu.experiments.fma_sta "$$out/fma" "$(STA)"

mixed-array: build
	@mkdir -p runs
	@set -e; out=$$(mktemp -d runs/mixed-array.XXXXXXXX); \
	echo "$$out"; \
	cmake -S . -B "$$out/q56" -DNPU_FIXED_EXP=ON -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release; \
	cmake --build "$$out/q56" --parallel $(JOBS); \
	bash npu/panel/build_isa.sh "$$out/obj"; \
	"$(NPU_PYTHON)" -m npu.integration.array_check "$$out/verify" "$$out/obj/Vnpu_isa_array" --fixed "$$out/q56"

isa-gemm: build
	@mkdir -p runs
	@set -e; out=$$(mktemp -d runs/isa-gemm.XXXXXXXX); \
	echo "$$out"; \
	"$(NPU_PYTHON)" -m npu.panel.native_check "$$out/verify" $(if $(PANEL_ARCHIVE),--archive "$(PANEL_ARCHIVE)")

panel: build
	@mkdir -p runs
	@set -e; out=$$(mktemp -d runs/panel.XXXXXXXX); \
	echo "$$out"; \
	"$(NPU_PYTHON)" -m npu.panel.check "$$out/verify"

operators: build
	@mkdir -p runs
	@set -e; out=$$(mktemp -d runs/operators.XXXXXXXX); \
	"$(NPU_PYTHON)" -m npu.oplab.coverage "$$out/basics"; \
	echo "$$out/basics/summary.json"

distributed: build
	bash npu/experiments/gemm_cost/regress.sh
	"$(NPU_PYTHON)" -m npu.experiments.gemm_cost.compile
	"$(NPU_PYTHON)" -m npu.experiments.gemm_cost.stress

stream: build
	mkdir -p reports/gemm-stream
	bash npu/experiments/gemm/build.sh
	@set -e; for phase in inputs run aot ports check_sv audit; do \
	  "$(NPU_PYTHON)" -m npu.experiments.gemm.$$phase; \
	done

network:
	@test -f "$(NPU_MESHSIM)" && test -x "$(NPU_MESHSIM)" || { echo "Set NPU_MESHSIM to a compatible AXI simulator. See docs/verification.md."; exit 1; }
	@test -x "$(NPU_PYTHON)" || { echo "Run make setup first or set NPU_PYTHON."; exit 1; }
	"$(NPU_PYTHON)" npu/sim/tests.py

qualification: build network
	@test ! -e "$(QUAL_OUT)" || { echo "Choose a new output directory with QUAL_OUT=..."; exit 1; }
	"$(NPU_PYTHON)" -m npu.qualify "$(QUAL_OUT)"
	"$(NPU_PYTHON)" -m npu.review "$(QUAL_OUT)" --deep
	"$(NPU_PYTHON)" -m npu.report.render "$(QUAL_OUT)" "$(QUAL_OUT)/report"
