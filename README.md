# NPU

从矩阵乘出发，设计一颗可编程的 16 核神经网络处理器。项目同时实现指令集、编译器、功能模型和 SystemVerilog 原型，让同一份程序能在不同层次上交叉验证。

第一个问题很具体。计算一个 16×16×16 的矩阵乘加需要 4,096 次 FMA。若每个核都能每拍接收一个这样的任务，16 个核需要多少数据？哪些输入可以复用？部分和放在哪里？最后一个结果何时才能交给下一个算子？这些问题决定了计算阵列、片上存储、互联和编译调度的设计。

[从零开始的设计方法](docs/methodology.md) · [芯片架构](npu/ARCHITECTURE.zh-CN.md) · [指令集](npu/ISA.zh-CN.md) · [编译与运行](npu/TOOLCHAIN.zh-CN.md) · [验证指南](docs/verification.md)

## 先跑一块矩阵

准备小端主机、Python 3.11、CMake 3.20+ 和支持 `_Float16` 的 C++17 编译器。第一个例子只用 Python 标准库。

```sh
make k16
```

[14 行汇编](npu/examples/k16.s)让 0 号核读取两个输入块，连续做两次矩阵乘加，再把一个结果块写回。[驱动程序](npu/examples/k16.py)检查全部 256 个输出和两个输入块。运行成功会看到 `C[0,0]=32, C[15,15]=8192`。可以[手算这两个数](docs/methodology.md#手算第一个程序)。

## 再跑一张计算图

安装 uv 后执行以下命令。首次安装 Python 依赖需要网络或本地包缓存。

```sh
make setup
make test
make demo
```

`make demo` 用固定种子合成一个 BF16 Transformer 模块，调用 `torch.export` 导出静态图，编译出每个核的指令，再通过 C++ 功能模型运行。它检查输出与 PyTorch 的误差，并逐位比较不同调度的结果。末行打印 `summary.json` 的路径。沿着同目录的 `attention/aot/` 可以从图、布局一直查看到每核汇编和机器码。

默认流程不需要模型权重、外部 RTL、网络仿真器或相邻工程。

## 设计结构

```text
静态计算图
    │  推导形状、融合、分配地址
    ▼
计算任务与分块计划
    ├── 每核指令 ──→ C++ 功能模型 / 指令时序模型 / 矩阵子系统 RTL
    └── 集群命令 ──→ 流式 GEMM RTL / 分布式结果区 RTL
```

| 想了解的问题 | 从这里读 |
|---|---|
| 软件可以控制哪些资源 | [ISA 规格](npu/spec/isa.json) 和 [程序合法性检查](npu/machine.py) |
| 如何把一张图交给 16 个核 | [前端](npu/frontend.py)、[布局与融合](npu/ir.py)、[内核生成器](npu/kernels.py) |
| 如何保证计算正确 | [C++ 模型](npu/cmodel/model.cpp)、[数值对照](npu/oracle.py)、[测试](npu/tests/) |
| 如何让计算、存储和通信协同 | [计算核](npu/tile/README.md)、[片上互联](npu/fabric/README.md)、[向量单元](npu/vector/README.md) |
| 如何区分依赖、带宽和流水线开销 | [时序模型](npu/sim/README.md)、[逐周期模型](npu/tile/cycles.py)、[设计实验](npu/experiments/README.md) |

## 验证范围

通用 ISA 有 28 条指令，支持 FP16、BF16 输入和 FP32 累加。16 核并发 RTL 覆盖矩阵计算、搬运与互联。向量、归约和特殊函数有独立验证路径。两种流式矩阵乘方案使用各自的实验命令。它们尚未全部集成到同一顶层。

项目处于硅前阶段。仿真周期不包含完整的主机和 DDR 链路，物理 SRAM、时钟、面积与功耗尚未签核。不同实验的完成条件见[验证指南](docs/verification.md)。
