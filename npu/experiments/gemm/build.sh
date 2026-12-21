#!/bin/bash
set -eu
source npu/env.sh
src=npu/experiments/gemm
out=runs/gemm-stream/build
mkdir -p "$out"
verilator --lint-only "$src/m16_stream.sv"
verilator --cc --exe --build -j 4 --Mdir "$out" -CFLAGS "-O3 -std=c++17 -fno-fast-math -ffp-contract=off" "$src/m16_stream.sv" "$PWD/$src/cosim.cpp"
# Keep the arithmetic loops in generated C++ to contain elaboration size.
# Sibling build dirs prevent make from reusing an object with different flags.
for config in 24fast 11 24 12 14; do
    lat=16
    if [[ "$config" == 24fast ]]; then lat=4; fi
    rb=${config:0:1}
    wb=${config:1:1}
    verilator --cc --exe --build -j 3 --unroll-count 1 --top-module m16_gemm --Mdir "$out/rtl$config" \
       -GLAT="$lat" -GRB="$rb" -GWB="$wb" -CFLAGS "-O3 -std=c++17 -DRB=$rb -DWB=$wb" npu/float/mesh16_fp.sv \
       "$src/m16_stream.sv" "$src/m16_k16_pipe.sv" "$PWD/$src/rtl.cpp"
done
