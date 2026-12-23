# NPU

从矩阵乘出发，设计一颗可编程的 16 核 NPU。每核是一套 **M16×N16×K16 3D TensorCore**，K 维展开为 16 个计算切片，整块延迟 121 拍。满流水时每核每拍执行 4,096 MAC。当前处于硅前原型阶段，通用 ISA 为 V0.3，仍在迭代。

第一个问题很具体。计算一个 16×16×16 的矩阵乘加需要 4,096 次 FMA。若每个核都能每拍接收一个这样的任务，16 个核需要多少数据？哪些输入可以复用？部分和放在哪里？最后一个结果何时才能交给下一个算子？这些问题决定了计算阵列、片上存储、互联和编译调度的设计。

[项目架构导览](docs/project-architecture.zh-CN.md) · [从零开始的设计方法](docs/methodology.md) · [指令集](npu/ISA.zh-CN.md) · [芯片架构](npu/ARCHITECTURE.zh-CN.md) · [验证指南](docs/verification.md)

## 设计主线

先定义指令对数据和状态的影响，再确定计算核、两级片上存储和自研 Mesh 如何实现这些行为。用手写汇编和小矩阵程序交叉验证，在 ISA 1.0 确定前，持续用算子和反例检验设计选择。

```text
16 核 · 每核 M16×N16×K16 · Core SPM / Shared SPM · Mesh
    ↓
ISA 与微架构草案
    ├─ C-Model（功能模型）  检查指令语义、数值和写回
    ├─ RTL                  验证发射、传输、仲裁与完成
    └─ P-Model（性能模型）  预测周期，定位等待与资源瓶颈
    ↓
汇编级算子验证 → 对照结果与轨迹 → 修订 ISA、微架构或调度
```

## 性能建模快速入口

先读[芯片架构](npu/ARCHITECTURE.zh-CN.md)，再选一段程序跟踪数据从 Shared SPM 到计算核、再写回的过程。下面三个模型可以共用同一份核程序。

| 想验证什么 | 代码入口 | 主要输出 |
|---|---|---|
| 数值、指令语义与写回是否正确 | [C++ 功能模型](npu/cmodel/model.cpp) | 执行后的存储镜像和指令轨迹 |
| 改变带宽或延迟后，瓶颈如何变化 | [指令时序模型](npu/sim/replay.py) 中的 `Profile` 和 `estimate()` | 估算周期、关键核和停顿分解 |
| 每条指令在哪一拍发射 | [逐周期模型](npu/tile/cycles.py) 和 [RTL 对照](npu/tile/correlate.py) | 矩阵发射、每级有效位、ACC 写回、传输和冲突计数 |

### 复现通用 ISA 的 K16 矩阵流水

准备好项目 Python 环境、Icarus Verilog 和 Verilator 后运行 `make tensor`。每次运行会在 `runs/tensor.*/verify` 生成一份独立报告。详见[验证步骤](docs/verification.md)和[验收记录](docs/fma-asap7.zh-CN.md)。

- `array16/square128` 是固定的 FP16 矩阵乘。16 份核程序合计发射 2,256 条指令，更新 512 个 K16 块，完成到排空为 1,571 拍。逐周期模型逐条核对 RTL，C-Model 检查每次 FP32 写回和最终 Shared 镜像。
- `array16/peak-fp16` 与 `peak-bf16` 使用预装到 VLM 的操作数，单独检查每核连续发射和全片同时满流水的区间。该区间只衡量矩阵执行能力。
- `sim.replay.estimate` 适合快速筛选调度。对同一 128³ 程序，`local_width` 为 16、32、64 B/拍时分别估算 2,189、1,837、1,745 拍。该模型与逐周期模型使用相同的矩阵时序，但对访存重叠、仲裁和网络的建模不同。

### 复现从供数到边缘写回的基础 GEMM

直接调用 `generate(task)` 或默认 `compile_export(ep, dest)`。对满足布局和容量条件的单次纯 GEMM，16 核 ROM 均生成 `MMA.PANEL M,N,K` 和 `EXIT`。两条指令使用普通取指、译码和退出逻辑，无须传入单独的集群命令。其他算子、形状和显式串行对照沿用逐指令路径。

运行 `make isa-gemm` 复核[7 nm FMA、跨面板交错和写回](docs/fma-asap7.zh-CN.md)。每核另有 16 KiB 数据缓存，8 片 Shared 各读 128 B/拍、各写 2×256 B/拍。预检和命令流水化增加 12 拍，当前模型预估 512³ 和 1024³ 分别为 4,028 和 16,759 拍，包含边缘写回和 EXIT。复测范围见[整改记录](docs/remediation.zh-CN.md)。输入按面板布局驻留，重排与 DDR 另计。回归也覆盖全片 2 KiB/拍的窄版。[上一版面板实验](docs/gemm-panels.zh-CN.md)保留为历史对照。

物理仿真使用 ASAP7 预测型 7 nm 标准单元库。以 1 GHz 为目标，带反馈和局部停顿使能的标量 FMA 在限制五输入门映射后，慢角建立余量为 58 ps。[ASAP7 单核阶段一报告](docs/asap7-stage1.zh-CN.md)对照 1 GHz 和 813 MHz。后者取矩阵链慢角参考频率的约 80%。矩阵单坐标链通过，联合发射、向量和互联仍有时序违例。

## 先跑一块矩阵

准备小端主机、Python 3.11、CMake 3.20+ 和支持 `_Float16` 的 C++17 编译器。第一个例子只用 Python 标准库。

```sh
make k16
```

[14 行汇编](npu/examples/k16.s)让 0 号核读取两个输入块，连续做两次矩阵乘加，再把一个结果块写回。[驱动程序](npu/examples/k16.py)检查全部 256 个输出和两个输入块。运行成功会看到 `C[0,0]=32, C[15,15]=8192`。可以[手算这两个数](docs/methodology.md#手算第一个程序)。

接着看[不依赖框架的 16 核矩阵验证](docs/verification.md#独立验证指令与矩阵子系统)。它直接生成矩阵核程序，比较整数点积、C-Model 和 RTL 写回，再逐条核对发射时刻。

## 验证范围

通用 ISA 有 29 条指令，支持 FP16、BF16 输入和 FP32 累加。16 核并发 RTL 覆盖矩阵计算、搬运与互联。向量、归约和特殊函数有独立验证路径。D6、D7 保留独立顶层。V0.3 的 D8 在通用 ROM 中译码，复用每核同一套矩阵流水。旧版 AOT 包需要重新编译。

项目处于硅前阶段。仿真周期不包含完整的主机和 DDR 链路，物理 SRAM、时钟、面积与功耗尚未签核。不同实验的完成条件见[验证指南](docs/verification.md)。

## 可选的编译器原型

基础算子开发与编译器原型可以并行推进。当前自动调优使用独立数值参考筛选候选，图编译示例另行检查融合、地址复用和多次启动。两者的依赖和验证范围见[编译与运行](npu/TOOLCHAIN.zh-CN.md)。

已安装 uv 时，可按以下顺序运行合成示例。首次安装 Python 依赖需要网络或本地包缓存。

```sh
make setup
make test
make demo
```

`make demo` 比较同一合成 BF16 模块的多种调度，末行打印 `summary.json` 的路径。该示例无需真实模型权重、外部 RTL 或网络仿真器。

[整改计划与逐项验收记录](docs/remediation.zh-CN.md)

### V0.3 整改验收

使用 `make mixed-array` 复查 16 核混合执行与全局中止，使用 `make local-sta` 复查本地 ASAP7 控制与 FMA 路径。运行 `python -m npu.release runs/<新目录>` 登记同版本证据。默认只做定向验收，完整软件核对需追加 `--full`。当前范围与已知缺口见[逐项整改记录](docs/remediation.zh-CN.md)。
