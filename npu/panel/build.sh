#!/bin/bash
set -eu
source npu/env.sh
out=$1
compact=${2:-0}
mkdir -p "$out"
src=(npu/float/npu_fp{,_tile}.sv npu/rtl/npu_{decode,core_ctrl}.sv npu/fabric/npu_*.sv npu/tile/npu_*.sv npu/panel/npu_*.sv npu/panel/panel_array.sv)
verilator -Wall "-GCOMPACT=1'b$compact" --unroll-count 1 --top-module panel_array --Mdir "$out" \
  --cc --exe --build -j 4 -CFLAGS "-O3 -std=c++17 -DCOMPACT=$compact" "${src[@]}" "$PWD/npu/panel/check.cpp"
