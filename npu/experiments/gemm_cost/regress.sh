#!/bin/bash
set -eu
source npu/env.sh
out=runs/gemm-distributed
mkdir -p "$out" reports/gemm-distributed
python3 -m npu.experiments.gemm.inputs --out "$out/inputs"
python3 -m npu.experiments.gemm_cost.order --check
bash npu/experiments/gemm_cost/build.sh > "$out/build.log" 2>&1
python3 -m npu.experiments.gemm_cost.run > "$out/run.log" 2>&1
tail -1 "$out/run.log"
python3 -m npu.experiments.gemm_cost.remote > "$out/remote.log" 2>&1 &
a=$!
python3 -m npu.experiments.gemm_cost.edge > "$out/edge.log" 2>&1 &
b=$!
wait "$a"
wait "$b"
tail -1 "$out/remote.log"
tail -1 "$out/edge.log"
