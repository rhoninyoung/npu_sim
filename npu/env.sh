# Source from the NPU root, in bash or zsh. Never discover adjacent worktrees.
if [ ! -f "$PWD/npu/spec/isa.json" ] || [ ! -f "$PWD/CMakeLists.txt" ]; then
    echo "Run source npu/env.sh from the NPU project root" >&2
    return 1
fi
export NPU_ROOT="$PWD"
export NPU_BUILD="${NPU_BUILD:-$NPU_ROOT/build}"
export NPU_PYTHON="${NPU_PYTHON:-$NPU_ROOT/.venv/bin/python}"
export NPU_MESHSIM="${NPU_MESHSIM:-$NPU_ROOT/.local/bin/meshsim}"
export PATH="$NPU_ROOT/.venv/bin:$NPU_ROOT/.local/tools/icarus-verilog/13.0/bin:$NPU_ROOT/.local/tools/verilator/5.054/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
export NPU_FIXED_BUILD="${NPU_FIXED_BUILD:-$NPU_ROOT/build-q56}"
