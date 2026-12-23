# NPU 项目架构导览

项目目标是从零设计一颗可编程的 16 核 NPU。当前通用 ISA 为 **V0.3 硅前原型**，指令语义和微架构仍在迭代，ISA 1.0 尚未冻结。

架构评审从 ISA 与微架构开始，接着看功能模型（C-Model）、RTL 和性能模型（P-Model）如何相互验证，再用汇编级算子检验设计。编译器原型独立推进，框架接入仅在讨论图编译时展开。通用矩阵流水已从 `82e94a0` 基线升级，周期变化见[同 ROM 验收记录](tensorcore-k16.zh-CN.md)。

## 1　从一次矩阵乘加定义 ISA 与微架构

一条 M16×N16×K16 矩阵乘加执行 4,096 次 FMA。A、B 各占 512 B，FP32 部分和占 1 KiB。若一对输入都要经 32 B/拍的本地端口读入，仅传输就至少需要 32 拍。于是，指令要能表达输入复用和部分和保留，微架构要为数据搬运、计算、写回安排端口与仲裁。推导见[设计方法](methodology.md)。

```text
设计目标    16 核 · M16×N16×K16 · 两级 SPM · 自研 Mesh
    ↓
ISA 草案    指令、地址、精度、依赖、结果何时可见
    ↕
微架构草案  执行单元、端口、缓冲、路由与仲裁
    ↓
手写汇编或独立生成的核程序
    ├─ C-Model    对照独立数学参考，核对写回与状态
    ├─ RTL        核对发射、实际传输和完整结果
    └─ 性能模型   预测资源占用与停顿，逐拍对照适用的 RTL
    ↓
汇编级 Kernel → 数值验证 → 性能筛选 → 反例与瓶颈
    └─ 返回检查指令语义、微架构或调度，保留对照程序
```

这是研发迭代顺序。C-Model 和 RTL 可以在初版语义明确后并行实现。每次比较先固定程序、输入、精度与完成条件。若改了程序，先证明结果等价，再讨论调度收益。若改了硬件参数，先固定原程序，随后再单独评估重新调度的效果。

### 一次启动的四条约定

1. **程序**　[ISA 规格](../npu/spec/isa.json) 定义 29 条 64 位指令。[汇编器](../npu/isa.py) 生成 `c00.bin` 至 `c15.bin`。空闲核仍提交一条 `EXIT`。PC 指向静态指令，seq 标识循环展开后的动态序号。
2. **所有权**　同一启动内只读块可多核共享。某核写入的 Shared 块不能再由其他核访问。因此 [C-Model](../npu/cmodel/model.cpp) 可以逐核执行，得到可与并发实现核对的功能结果。
3. **完成与可见性**　每核有 4 个 DMA token。收到完成事件后仍要执行 `WAIT` 才能复用 token。全部核退出、在途操作排空后，下一次启动才能使用结果。跨启动保留 Shared，不依赖本地槽位残留。
4. **数值**　每块为 16×16 个 16 位元素，占 512 B。矩阵乘按 K 递增做 FP32 融合乘加，存回时舍入。融合若省略了中间存储，仍要用 `VROUND` 保留原有舍入点。指数函数还须区分默认 `exp.host_float` 与候选 `exp.q56.v1`。

### 从单核汇编走到 16 核

1. 读 [k16.s](../npu/examples/k16.s)，运行 `make k16`。0 号核只搬入一对输入，用 `LOOP` 将同一条 `MMA` 执行两次。[驱动](../npu/examples/k16.py) 用整数公式检查全部 256 个输出和两个输入块，无需模型框架。
2. 读 [tile/check.py](../npu/tile/check.py)。它直接构造矩阵任务和调度计划，生成每核程序，先对照整数点积与 C-Model，再检查 16 核 RTL 的实际写回。这里用 `MMA.Z` 启动累加，避开了上一个例子中并发矩阵顶层尚未实现的 `VFIL` 和 `V2ACC`。
3. 按[独立验证步骤](verification.md#独立验证指令与矩阵子系统)对同一组 16 核程序做逐周期预测，逐条核对发射时刻。到这一步，已能独立检验矩阵计算、两级存储和互联。

## 2　微架构如何实现一次搬运和计算

```text
Shared SPM 的 8 个切片
          ↕  读请求、数据、写响应 3 张 6×6 XY 网络
4×4 计算核阵列中的一个核
          ↕  网络接口 NI 与 TDMA，4 × 128 B ↔ 16 × 32 B
Core SPM，16 个 bank
          ├─ LDS → VLM（16 个 FP32 块槽）→ MMA → ACC（8 个 FP32 块槽）
          │          ↕ 向量、归约、转置、特殊函数     ↕ ACC2V / V2ACC 与 VLM 互通
          └─ VST ← VLM                 或    STS ← ACC
```

上图展示 ISA 可见的数据通路。具体 RTL 覆盖见下表。通用矩阵顶层中央有 16 个核，左右各 4 个 Shared 切片。块号 `s` 按 `(s ^ (s >> 3)) & 7` 选片。读返回与写载荷竞争同一数据平面。每个有向数据口每拍可传 128 B，核侧一次处理 32 B。网络跑满时，本地 bank 仲裁和宽度转换仍可能让核等待。

| 结构或顶层 | 实际连接 | 能验证什么 |
|---|---|---|
| [rtl/npu_cluster.sv](../npu/rtl/npu_cluster.sv) | 16 路控制器、译码、循环、依赖和 DMA 完成信号 | 发射身份、反压、异常取消与排空。控制测试不计算浮点结果 |
| [integration/system_tb.sv](../npu/integration/system_tb.sv) | 一套控制、[矩阵](../npu/float/README.md)与[向量](../npu/vector/README.md)执行器逐核复用，行为级 DMA 和 SPM | 默认 27 条指令，[VEXP](../npu/integration/exp_check.py) 单独启用。[rtl_graph.py](../npu/rtl_graph.py) 把本次 RTL 输出直接作为下次输入，逐次检查图结果 |
| [tile/npu_array.sv](../npu/tile/npu_array.sv) | 1 或 16 个 [npu_tile](../npu/tile/npu_tile.sv)，每核含 [compute](../npu/tile/npu_compute.sv)、[local](../npu/tile/npu_local.sv)、[NI](../npu/fabric/npu_ni.sv)，共同连接 [Mesh](../npu/fabric/README.md) 和切片 | 9 条矩阵相关指令的并发计算、局部冲突、传输和完成。LDS、STS 期间停止取指，矩阵流水和网络可继续推进 |
| [原生 D8](native-gemm.zh-CN.md) | V0.3 直接由 16 份 ROM 共同发射，隐藏反馈与结果队列 | `make isa-gemm` 用默认 AOT 复核同一组程序在 C++、RTL、P-Model 的行为 |
| [旧 D8](panel-gemm.zh-CN.md) | 在 npu_array 的同一套矩阵流水前选择普通核或面板供数，独立回传 | `make panel` 核对三个配置的有效吞吐、队列和最后一次边缘写回 |
| [D6](../npu/experiments/gemm/README.md) 与 [D7](../npu/experiments/gemm_cost/README.md) | 两套独立集群顶层，静态行列多播、面板缓存与 K16 流水 | D6 计到写回边缘 Shared。D7 计到就近写完并发布，[远端读取](../npu/experiments/gemm_cost/remote.py)和[回传边缘](../npu/experiments/gemm_cost/edge.py)另计 |

### 软件容量、仿真实例和算术峰值

- [软件地址上限](../npu/spec/isa.json) 为每核 Core SPM 8 MiB、全局 Shared 32 MiB、每核 ROM 65,536 字。[并发矩阵仿真配置](../npu/tile/README.md) 为每核 32 KiB、全局 256 KiB、每核 256 字。前者描述能编码的空间，后者描述已验证的实例。
- 每核是一套 M16×N16×K16 3D TensorCore。K 维的 16 个切片各自更新 16×16 个部分和，独立矩阵块每拍可发射一条，121 拍后可取用结果。满流水时每核 4,096 MAC/拍，16 核共 65,536 MAC/拍，按每次 FMA 两次浮点操作计为 131,072 FLOP/拍。连续读改写同一 ACC 需要间隔 121 拍。

## 3　如何判断同一份程序算得对、跑得快

| 问题 | 入口与输入 | 结果如何解释 |
|---|---|---|
| 数值正确吗 | [C-Model](../npu/cmodel/model.cpp) 读 ROM 和 Shared 输入 | 指令语义、完整镜像。命令行版另出 `trace.csv` 与 `effects.csv`。不提供并发时延 |
| 哪个调度值得继续测 | [sim.replay.estimate](../npu/sim/replay.py) 读 ROM 与资源配置 | `ANALYTICAL_ESTIMATE`，允许指令重叠，估算关键核、带宽与停顿 |
| 网络竞争改变结果吗 | [sim.replay.replay](../npu/sim/replay.py) 经 [AXI 适配器](../npu/sim/meshsim.py) 调用外部 `meshsim` | DMA 完成时刻反馈给核调度，迭代至请求时刻稳定。含网络反馈的结果标为 `HYBRID_ESTIMATE` |
| 矩阵顶层在哪拍发射和写回 | [tile.cycles](../npu/tile/cycles.py) 独立推演 ROM、bank、队列和握手，[correlate](../npu/tile/correlate.py) 对照 RTL | 比较 cycle、core、seq、pc、写回槽、写回时各级有效位及传输计数，另核对指令字和结果镜像。仅适用于相应矩阵顶层 |
| 距理想资源下界还有多远 | [op_replay](../tools/op_replay.py)、[roofline](../tools/roofline.py)、[op_view](../tools/op_view.py) | 区分算法工作量、实际指令和资源约束。下界假设资源能充分重叠，不能直接作为完成时刻 |

### 同一套 RTL 上的两种调度

**用同一组 128³ FP16 GEMM 看调度效果。** 早期 16 拍矩阵流水上的 1,461 和 1,451 拍已失效。当前 121 拍流水重放 `array-search/winner` 和 `early-store/square128/picked`，两份 ROM 输入与输出镜像相同，各发射 2,256 条动态指令。原方案 1,544 拍，提前写回方案 1,867 拍，后者慢 323 拍。关键核从 C03 变为 C13，矩阵依赖多等 379 拍，其他等待减少 56 拍。两者还改变了核映射与预取窗口，不能把全部差异归给提前写回。[本轮复测入口](../npu/experiments/xy_ranking.py)使用历史原始 ROM 和当前 C-Model、逐拍模型及并发 RTL。

这个比较只改变通用程序，硬件相同。若比较 D6 与 D7，还需统一输入重排和结果消费位置。若比较快速估算与 RTL，还需先统一执行重叠、端口和阻塞规则。

## 4　算子如何反向检验架构

[基础算子](../npu/oplab/coverage.py) 可以用 [standalone](../npu/kernels.py) 直接描述形状与操作。`Buffer` 给出形状与起始块，`Task` 声明输入、输出和读写权限，`Plan` 选择分块、核映射、预取和写回批量。生成器把这些决定展开成核指令。

1. **先检查程序与数值。** [machine.verify](../npu/machine.py) 检查初始化、令牌、跨核冲突与输出覆盖。[NumericGate](../npu/oplab/gate.py) 在两个种子上运行候选 ROM，核对独立参考与非输出区字节。
2. **再筛选性能。** [tune.search](../npu/tune.py) 保留保守调度作对照，比较周期、搬运字节与链路占用。纯 mm 候选满足矩阵逐拍模型限制时，默认按发射与排空周期复排。混合程序单列估算，显式 blocking 和 streaming 目标再走[扩展搜索](../npu/tile/target.py)。
3. **用反例决定改哪一层。** 例如融合后省去了中间写回，仍需验证原有舍入点。若移除 `VROUND` 后结果变化，该候选在计成本前就应被拒绝。若结果相同但等待增加，则检查指令次序、端口冲突和网络竞争。

ISA 1.0 确定前，持续针对指令和微架构提出替代设计，再用反例、数值与时序证据裁决。基础算子与融合算子分别验收。算子库按版本发布已验证的实现，供独立开发的编译器定期参考。

## 5　工程地图与验证进度

| 工作 | 源码路径 | 验证范围与限制 |
|---|---|---|
| 算子开发与交接 | [coverage](../npu/oplab/coverage.py)、[组合图](../npu/oplab/graphs.zh-CN.md)、[round](../npu/oplab/round.py)、[RTL 对照](../npu/oplab/rtl.py)、[publish](../npu/oplab/publish.py) | 本机 26 个基础算子 × 2 精度 × 2 类形状共 104 组通过功能与代理成本检查，6 组组合图另做功能 RTL 对照。发布目录由分析工具复核，通用编译器直接调用生成器与数值检查，未自动导入 `catalog.json` |
| 独立校验 | [validation](../npu/validation/export_set.zh-CN.md)、[challenge](../npu/challenge/README.md)、[exp](../npu/exp/README.md)、[tests](../npu/tests/) | 分开检查框架导出、数值反例、指数实现和程序拒绝条件 |
| 结构探索 | [analysis](../npu/analysis/README.md)、[reprice](../npu/analysis/reprice.py)、[experiments](../npu/experiments/README.md) | 地址容量、固定程序改参数、完成通知、掩码等待、本地存储和单核流水。实验结果需分别确认是否已接入主路径 |
| 回归与汇报 | [bench](../npu/bench.py)、[qualify](../npu/qualify.py) → [review](../npu/review.py) → [render](../npu/report/render.py) | 主回归 24 个阶段。算子发布、D6 与 D7 各有独立流程，主回归中的 `stream` 指通用提前写回实验 |
| 构建与产物 | [Makefile](../Makefile)、[CMake](../npu/CMakeLists.txt)、[验证指南](verification.md) | `build*/` 存放构建产物，`runs/` 保存程序、输入和逐次记录，`reports/` 汇总，`dist/` 存放交接包。这些本机目录不随 Git 源码提供 |

本机 `runs/qualification` 的 24 个阶段记录来自改动前。新流水复跑了其中的 14 组矩阵程序，共 20,570 条发射记录，另有两组满流水仿真。逐周期模型与本次 RTL 的发射和写回时刻一致。该结论限于这些合法程序。完整矩阵、向量、特殊函数和全局异常处理尚未在同一个 16 核顶层联合验证。主机与 DDR 全链路、物理 SRAM、跨时钟域、整芯片时序、面积与功耗仍未闭合，所有性能结果均为硅前证据。

### 阅读与复核

- 查硬件限制时对照[芯片架构](../npu/ARCHITECTURE.zh-CN.md)、[指令说明](../npu/ISA.zh-CN.md)和[各 RTL 顶层](../npu/tile/README.md)的适用范围。
- 复核矩阵流水可执行 `make tensor`。全套回归需按[验证指南](verification.md)指定新的输出目录，`npu.review --deep` 会检查源码摘要和预测，旧归档应搭配对应版本。
- 需要了解编译器原型时，再读[从静态图到每核程序](../npu/TOOLCHAIN.zh-CN.md)。当前算子搜索用 PyTorch [计算参考值](../npu/oracle.py)，无需导出计算图。图编译示例另行检查合成输入下的融合、布局与输出一致性，尚不能证明完整模型部署能力。
