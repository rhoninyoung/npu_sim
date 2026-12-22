# 怎样验证一个设计决定

所有命令均从项目根目录启动。默认输入由固定种子或整数公式生成。构建、波形、运行镜像和报告分别留在本地，源码包不含预先跑好的结果。

## 独立验证指令与矩阵子系统

只检查汇编与 C-Model 时，按[基础构建要求](../README.md)运行 `make k16` 即可。该程序用 `VFIL` 和 `V2ACC` 清零，超出当前并发矩阵 RTL 的指令子集。下面的第二步改用 [synthetic()](../npu/tile/check.py) 生成 16 核程序，计算 64×32 与 32×64 两个矩阵的乘积。

这条路径使用 Python 标准库、C++ 模型和 Icarus Verilog。确保 `iverilog` 与 `vvp` 在 PATH 中。仓库本地已有工具时可先执行 `source npu/env.sh`。以下命令使用独立的临时构建和输出目录，无需 `make setup`。

```sh
work=$(mktemp -d)
NPU_BUILD="$work/build" make k16
NPU_BUILD="$work/build-k16" python3 -E -S -B npu/tile/check.py "$work/array" --cores 16
python3 -E -S -B - "$work" <<'PY'
from pathlib import Path
import sys
from npu.tile.correlate import one
root = Path(sys.argv[1])
for dtype in ("fp16", "bf16"):
    print(dtype, one(root / "array" / dtype, root / "prediction" / dtype, 16)["cycles"])
PY
```

先将独立整数点积与 C-Model 对照，再用同一组矩阵程序和输入核对 RTL 的 Shared 镜像。最后一步从程序独立预测发射时刻，与 `array/<精度>/issue.csv` 逐条比较。当前 FP16、BF16 样例各发射 288 条指令，均为 379 拍。周期只描述当前并发矩阵子系统。

### 通用矩阵流水验收

运行 `make tensor` 可生成单核和 16 核共七组仿真，包含两种精度的满流水测试。入口为 [tensor_check.py](../npu/tile/tensor_check.py)。在输出目录中，`cmodel/matrix.csv` 保存每次矩阵操作的 256 个 FP32 码字，RTL 的 `matrix.csv` 还记录写回时刻、目的槽和各级有效位。同名的 `*-prediction/` 目录只用 ROM 和容量生成发射与写回预测。验收条件及限制见[验证记录](tensorcore-k16.zh-CN.md)。

### 从通用 ROM 验证基础 GEMM

运行 `make isa-gemm` 检查默认编译、加载器、C-Model、16 核 RTL 和 P-Model 使用同一份 ROM。结果和独立综合步骤见[原生 GEMM 验证](native-gemm.zh-CN.md)。`make panel` 保留用于旧描述符的对照。

### 旧 D8 的供数、峰值与回写

运行 `make panel`。在本次 `runs/panel.*/verify/` 中，`summary.json` 和 `profile.csv` 记录计数、源码摘要与 3 种配置的结果。每例的 `search.json` 记录 C-Model 数值准入和候选排序，`trace.csv` 为逐拍 RTL 观测。复核下界、原始程序和布局代价见 [D8 验证记录](panel-gemm.zh-CN.md)。本项独立于 24 阶段回归。

## 其余回归入口

以下 Makefile 目标中，除 `make k16` 外，建议先执行 `make setup` 准备项目 Python 环境。`make rtl` 是上述矩阵 RTL 测试的常规构建入口，逐周期对照可按上节单独运行。

| 命令 | 额外工具 | 成功说明了什么 |
|---|---|---|
| `make k16` | 仅需基础构建环境与 Python 标准库 | 直接执行 16×16 矩阵乘加，逐字节核对两块输入和一块输出 |
| `make test` | 无 | 汇编、程序合法性、数值语义和编译路径通过单元测试。缺少网络仿真器时基础路径仍可用 |
| `make tensor` | Icarus、Verilator、项目 Python 环境 | 对齐 C-Model、RTL 和逐周期模型，验证每核 II=1 和跨核同时满流水 |
| `make isa-gemm` | Verilator、项目 Python 环境 | 核对通用 D8 集体指令、自动回落、非等分面板与 16 KiB 数据缓存 |
| `make panel` | Verilator、项目 Python 环境 | 复用普通核和完整 K16 流水，核对面板命令的输出、读写地址、发射、退休及排空 |
| `make rtl` | Icarus Verilog、vvp | 用 16 核矩阵子系统执行两种精度，核对完整存储镜像、指令发射和传输计数 |
| `make operators` | 无 | 逐算子检查不同精度和形状的数值输出、编译候选与指令 |
| `make distributed` | Verilator | 检查分布式结果区的本地写入、跨核读回、静态回传、非法命令和随机停顿 |
| `make stream` | Verilator、Icarus Verilog、vvp | 检查集中写回的分块选择、数据、端口配置、编译命令和两种仿真器的结果 |
| `make demo` | 无 | 合成 BF16 模块经导出、编译和 C++ 执行后通过数值检查，不同调度的结果逐位相符 |

软件测试需要 [README 中的构建环境](../README.md)。RTL 实验验证过 Icarus Verilog 13.0 和 Verilator 5.054。把它们放在 PATH 中即可。两个矩阵乘实验都自行生成同一组 12 种形状、两种精度的输入，分别记录在 `runs/gemm-stream/` 和 `runs/gemm-distributed/`，汇总在 `reports/` 下。重复执行会更新这两组输出。

检查一次 `make demo` 时，从命令末行的 `summary.json` 开始，按变体查看 `aot/manifest.json` 中的输入、输出和逐次启动信息，再查看 `result/result.json`。如果图上两个变体的输出有差异，先找第一个不同的张量，再核对它的舍入边界、存储地址和生产指令。仅凭最后的相对误差难以区分浮点次序与数据搬运错误。

## 可选的网络反馈与全量回归

指令估算使用本项目的[资源模型](../npu/sim/replay.py)。若要让网络返回的逐笔完成时刻影响指令发射，需要额外提供兼容的外部事务仿真器。接口为 `meshsim axi CONFIG AXI_CSV OUTPUT_DIR`，命令参数、字段、逐笔身份与排空检查见 [AXI 适配器](../npu/sim/meshsim.py)。此程序不随源码分发。显式请求回放时，程序缺失或事务不一致都会报错。

```sh
export NPU_MESHSIM=/path/to/meshsim
make network
make qualification
```

`make qualification` 还需要上表的全部 RTL 工具。它按[阶段清单](../npu/qualify.py)构建输入，运行算子、计算图、网络、浮点与矩阵阵列检查，再做[交叉复核](../npu/review.py)。检查每个阶段的日志和 `*.pass.json`，最后打开 `runs/qualification/report/review.html`。输出目录必须是新路径，另一次运行可用 `make qualification QUAL_OUT=runs/check-2`。

[单核流水实验](../npu/experiments/pipeline/README.md)只需单核对照数据，也可在没有外部网络仿真器的情况下执行。先运行 `make build`，准备 Icarus 和 Verilator，然后运行以下命令。

```sh
source npu/env.sh
d=$(mktemp -d)
python3 npu/tile/check.py "$d/array1" --cores 1
python3 npu/experiments/pipeline/check.py "$d/run" --baseline "$d/array1"
python3 npu/experiments/pipeline/contract.py "$d/run/contract"
```

## 从算子追到时序瓶颈

以下分析使用默认的完整回归目录、同一套模型和仿真器。每组输出使用空目录。前四步分别生成基础算子、组合图、RTL 对照和可核查的算子目录。再生成逐指令回放与资源下界，最后打开 `reports/operators/roofline/index.html`。

```sh
source npu/env.sh
base=runs/operators
python3 -m npu.oplab.coverage "$base/basics"
python3 -m npu.oplab.round "$base/ops" --basic "$base/basics"
python3 -m npu.oplab.rtl "$base/ops" "$base/rtl"
python3 -m npu.oplab.publish "$base/basics" "$base/ops" "$base/release-2" --epoch 2
python3 tools/op_replay.py runs/op-profile/main
python3 tools/op_replay.py runs/op-profile/wide --wide-only
python3 tools/roofline.py runs/op-profile reports/operators/roofline
python3 tools/op_view.py reports/operators/roofline
```

比较任何两个结果时先核对形状、精度、程序、数据布局和完成条件。理想下界只回答资源足够时至少需要多少拍。网络联合模型给出指定参数下的估计。RTL 仿真记录相应顶层实际发生的边沿。以上均不能直接给出芯片的工作频率、功耗或应用实测时延。

## 参考资料

互联仿真、处理器接口和性能建模资料仅用于对照设计取舍。项目的行为由[指令规格](../npu/spec/isa.json)、模型和 RTL 定义，读者可以直接从[设计方法](methodology.md)开始推导。
