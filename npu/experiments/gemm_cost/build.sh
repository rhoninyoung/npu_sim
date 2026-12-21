#!/bin/bash
set -eu
source npu/env.sh
src=npu/experiments/gemm_cost
out=runs/gemm-distributed/build
mkdir -p "$out"
verilator -I"$src" --cc --exe --build -j 4 --unroll-count 1 --top-module lean --Mdir "$out" \
  -CFLAGS "-O3 -std=c++17" npu/float/mesh16_fp.sv "$src/lean.sv" "$src/lean_pipe.sv" "$PWD/$src/check.cpp"
verilator -I"$src" --cc --exe --build -j 4 --unroll-count 1 --top-module mapped --Mdir "$out-mapped" \
  -CFLAGS "-O3 -std=c++17" npu/float/mesh16_fp.sv "$src/lean.sv" "$src/lean_pipe.sv" \
  npu/fabric/m16_xy.sv npu/fabric/m16_df.sv "$src/mapped.sv" "$PWD/$src/remote.cpp"
