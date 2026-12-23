#!/bin/bash
set -eu
source npu/env.sh
out=$1
half_return=${2:-0}
mkdir -p "$out"
src=(npu/float/npu_fp{,_tile}.sv npu/vector/npu_{vec_fp,vec_sfu,vec_alu,vector}.sv npu/exp/npu_exp{,_lane}.sv npu/integration/npu_exp_dispatch.sv
     npu/rtl/npu_{decode,core_ctrl}.sv npu/fabric/npu_*.sv npu/tile/npu_*.sv npu/panel/*.sv)
verilator -Wall -DNPU_EXPERIMENTAL_EXP "-GHALF_RETURN=1'b$half_return" --unroll-count 1 --top-module npu_isa_array --Mdir "$out" \
  --cc --exe --build -j 4 -CFLAGS "-O3 -std=c++17" "${src[@]}" "$PWD/npu/panel/isa_check.cpp"
