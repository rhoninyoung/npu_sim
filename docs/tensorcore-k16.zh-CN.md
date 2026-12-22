# 通用 ISA 的 3D TensorCore 验收

> 本文记录原 16 拍实现。当前默认流水的延迟、面板时序与性能见[7 nm FMA 验证](fma-asap7.zh-CN.md)。

**每个 Core 为 M16×N16×K16。** 通用指令 `MMA.Z` 和 `MMA` 使用同一条 16 级流水。无反压时，独立矩阵块每拍可发射一条，发射后第 16 拍写回。FP16 和 BF16 的 16 核仿真均观察到每核连续 48 拍发射、连续 48 拍写回，其中 19 拍全片流水同时满载。

后续的[面板供数迭代](panel-gemm.zh-CN.md)保留这套 16 级流水，对同一套普通核增加可选集群入口，并复测下文两份优选 ROM。

## 计算和依赖

[通用矩阵流水](../npu/float/npu_fp_tile.sv) 沿用 [D6](../npu/experiments/gemm/npu_k16_pipe.sv) 与 [D7](../npu/experiments/gemm_cost/lean_pipe.sv) 的逐 K 结构。保留通用 ISA 的 VLM、ACC、每核 ROM 和自研 Mesh 接口，不要求集群描述符。原有按 K 分拍复用同一组运算单元的实现和配置已移除。

- 第 k 级计算全部 `P[m,n] = fma(A[m,k], B[k,n], P[m,n])`。级间寄存操作数、FP32 部分和与标签，逐 K 顺序与 C-Model 一致。每级同时更新 256 个元素，16 级并发处理 16 个不同的块。满载时每核 4,096 MAC/拍，16 核合计 65,536 MAC/拍，按乘加计两次运算为 131,072 FLOP/拍。
- [核控制](../npu/tile/npu_compute.sv) 允许 `MMA.Z` 连续覆盖同一 ACC。写回严格保序。读取旧值的 `MMA`、`STS` 等待该槽最新写入，写回当拍可旁路。最后一个结果可提交时才允许 `EXIT`。LDS 和 STS 阻塞取指期间，已发射的矩阵运算仍会推进。
- 保留 [V0.2](../npu/ISA.zh-CN.md) 的 28 条指令、编码和 8 个 ACC 槽。只有同槽读改写时，每 16 拍能推进一次。只交错 8 条长累加链，理想稳态上限为每 16 拍 8 条 MMA，即每核 2,048 MAC/拍。峰值测试用独立的 `MMA.Z`，反复覆盖的结果也全部核对。要持续保留 16 条独立累加链，需要额外的部分和状态与供数机制。

## 三方如何对齐

| 检查对象 | 独立依据 | 比较内容 |
|---|---|---|
| 指令与数值 | [C-Model](../npu/cmodel/model.cpp) 按序执行，CLI 加 `--matrix-trace` | 每核 seq、pc、指令字、ACC 槽、每次写回的 256 个 FP32 位型和最终 Shared 镜像 |
| 并发 RTL | [array_tb](../npu/tile/array_tb.sv) 观察真实发射和写回，不注入发射时刻 | 矩阵写回边沿、16 级有效位、数据、DMA 与本地访问计数、退出及排空。完整物理 Shared 含未分配哨兵共 256 KiB |
| 逐周期 P-Model | [cycles.py](../npu/tile/cycles.py) 从 ROM 和容量独立推进，按槽记录最新可用时刻 | [correlate.py](../npu/tile/correlate.py) 逐次核对发射、写回时刻、目的槽和有效位，还核对总周期、传输与冲突计数 |
| 快速 P-Model | [sim/replay.py](../npu/sim/replay.py) 使用相同的 16 拍延迟、1 拍发射间隔和双源读口 | 每核从首条矩阵指令到第一条 STS 之前比较相对发射和完成时刻。每种精度 16×59 共 944 次。LSU 和网络采用估算，整程序不要求周期相同 |

压测先通过真实 TDMA、WAIT 和 LDS 装入 8 个 VLM 块，再发射 48 条不同输入组合的 `MMA.Z`，轮换 8 个目的槽。每核各有 33 拍在写回时 16 级同时有效。第 534 至 552 拍，16 个核写回时的有效位均为 `ffff`。以 C00 为例，最后一条写 ACC7 的 `MMA.Z` 在 551 拍发射，依赖它的四次 `MMA` 分别在 567、583、599、615 拍发射，631 拍由 STS 读取。最后另发一条无后续存储的矩阵指令，验证退出排空。

## 固定原程序比较

下表用旧版 `runs/qualification` 中的 ROM、输入与期望镜像。逐核核验程序摘要、输入、输出和发射数，再比较从启动到排空的 Icarus 仿真拍数。保留原调度，未用新搜索结果替换基线。

| 原有样本 | 精度 | 旧周期 | 本次周期 |
|---|---|---:|---:|
| 单核 32×48 乘 48×32 | FP16、BF16 | 842 | 638 |
| 16 核 64×32 乘 32×64 | FP16、BF16 | 398 | 379 |
| 16 核导出图 64×48 乘 48×64 | FP16、BF16 | 539 | 495 |
| 128³ 列优先 | FP16 | 2,027 | 1,488 |
| 128³ 网格 | FP16 | 2,016 | 1,472 |
| 128³ trial-00 | FP16 | 5,268 | 4,811 |
| 128³ trial-11 | FP16 | 2,014 | 1,470 |
| 128³ 原搜索优选 | FP16 | 1,991 | 1,461 |
| 128³ 原提前写回 | FP16 | 1,895 | 1,451 |
| 128×97 乘 97×128 原集中写回 | BF16 | 1,908 | 1,504 |
| 128×97 乘 97×128 原提前写回 | BF16 | 1,856 | 1,516 |

14 组旧程序核对 20,570 次发射、4,152 次矩阵写回。加上两组满流水压测，合计 24,090 次发射、6,072 次矩阵写回，逐位检查 1,554,432 个 FP32 结果。标准七组测试与这 16 组有重合，计数不重复累加。

**峰值和实际 GEMM 的差距。** 128³ 列优先同 ROM 周期降低 26.59%。关键核 C14 的 1,488 拍分解为发射 141、本地读 1,024、本地写 64、等读 156、等写 95、额外存储间隔 8。计算与这些工作重叠，无额外矩阵依赖等待。全程有效利用率为 `128³ / (1,488 × 16 × 4,096) ≈ 2.15%`。同一程序快速模型估算 1,758 拍，含外部网络反馈的模型估算 1,756 拍，逐周期模型为 1,488 拍。

**旧调度会改变排序。** K=97 的两个程序在新流水上均由 C00 最晚退出。提前写回节省 51 拍写等待，同时新增 60 拍矩阵依赖等待和 3 拍存储间隔，净增加 12 拍。

## 换用新时序重新搜索

分别以 FP16 的 128³ 和 BF16 的 128×97 乘 97×128 为输入，通过 [search](../npu/tune.py) 和 [choose](../npu/tile/target.py) 对每个形状检查 82 份不同的候选 ROM。每个候选先经 C-Model 与数学参考检查，再按新时序计费。选出的两份程序使用上述原始输入分别复跑 16 核 RTL。逐次发射、矩阵结果、时刻和最终镜像全部通过。这两组单独列出，不计入固定原程序的比较。

| 形状 | 共同分块和映射 | 选中的写回方式 | 逐周期预测 | RTL |
|---|---|---|---:|---:|
| 128³ | 2×2 输出块，列优先，预取窗口 3 | 提前写回，rotation=3 | 1,422 | 1,422 |
| K=97 | 2×2 输出块，列优先，预取窗口 3 | 集中写回 | 1,469 | 1,469 |

## 复跑

在项目根目录按[验证指南](verification.md)准备 Python、C++、Icarus 和 Verilator。标准测试无需外部网络仿真器。

```sh
source npu/env.sh
make test
make tensor
```

本次 `make test` 通过 31 项单元测试。另用配置好的外部网络仿真器执行 `make network`，通过 11 项测试。单核和 16 核参数都通过了 Verilator 严格 lint。对真实写回记录的副本分别注入周期、目的槽、有效位、FP32 数据错误，校验器均拒绝。

[测试入口](../npu/tile/tensor_check.py) 输出到新的 `runs/tensor.*/verify/`。查看 `summary.json`，再对照用例下的 `issue.csv`、`matrix.csv`、`cmodel/matrix.csv` 和相邻 `*-prediction/`。保有原 14 组归档时，可运行扩展对照。以下各命令使用独立输出目录。

```sh
d=$(mktemp -d)
"$NPU_PYTHON" -m npu.tile.tensor_check "$d/compare" --baseline runs/qualification
"$NPU_PYTHON" npu/float/check.py "$d/float"
"$NPU_PYTHON" npu/float/feedback.py "$d/feedback"
"$NPU_PYTHON" npu/integration/tests.py "$d/system"
```

[独立执行器测试](../npu/float/README.md) 还覆盖 210,441 个标量探针、反压、复位、错误注入。独立 FP16 128³ 用 16 条交错累加链，每隔 16 拍将尾级结果直接反馈，连续 512 拍输出，全部部分和与整数点积一致。它绕过了通用核的 8 个 ACC 槽。[联合功能测试](../npu/integration/README.md) 逐核复用一套执行器，覆盖默认 27 条指令。16 核并发顶层仍覆盖 9 条矩阵和控制指令。

可用以下命令复核调度候选的选择。使用 `streaming=True` 会同时保留集中写回和提前写回方案。完整编译与仿真入口见 [early.py](../npu/tile/early.py)。

```sh
"$NPU_PYTHON" - <<'PY'
import torch
from npu.kernels import standalone
from npu.tune import search
from npu.tile.target import choose

torch.set_num_threads(1)
for k, dtype in [(128, "fp16"), (97, "bf16")]:
    task = standalone("mm", [(128, k), (k, 128)])
    trials = choose(task, search(task, dtype=dtype), task.blocks, streaming=True)
    plan = trials["trials"][trials["winner"]]
    print(k, len(trials["trials"]), plan["cycles"], plan["plan"], plan.get("rotation"))
PY
```

本次为硅前 RTL 仿真。每核每拍同时采样两块 FP32 VLM 需要 2 KiB/拍的逻辑读带宽。未验证物理寄存器文件、SRAM、布线、综合后面积、时钟频率或功耗。旧的 24 阶段全套验收、VCS 和芯片实测不计入本次通过项。
