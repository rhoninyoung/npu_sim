# NPU 源码导览

从[项目架构导览](../docs/project-architecture.zh-CN.md)了解设计目标，再沿着 [K16 汇编](examples/k16.s) 看一条指令怎样改变机器状态。跟踪多核并发时，使用[矩阵子系统的独立程序](tile/check.py)。

| 层次 | 入口 | 要回答的问题 |
|---|---|---|
| 设计约束 | [指令集](ISA.zh-CN.md)、[微架构](ARCHITECTURE.zh-CN.md) | 软件能控制哪些资源，硬件如何供数和保存部分和 |
| 指令语义 | [汇编器](isa.py)、[合法性](machine.py)、[C-Model](cmodel/model.cpp) | 程序能够读写哪些地址，在哪一步舍入 |
| RTL | [控制](rtl/README.md)、[计算核](tile/README.md)、[网络](fabric/README.md) | 指令什么时候能发射，结果什么时候可见 |
| 3D GEMM | [集体指令](panel/isa.py)、[矩阵顶层](tile/npu_isa_array.sv)、[逐拍时序](panel/timing.py) | 哪些形状能在边缘写回后仍接近峰值，见[RTL 仿真周期](../docs/native-gemm.zh-CN.md) |
| 性能与验证 | [指令时序](sim/README.md)、[逐周期模型](tile/cycles.py)、[RTL 对照](tile/correlate.py)、[验证指南](../docs/verification.md) | 哪些等待来自本地存储、计算或传输，哪些预测可逐拍核对 |
| 算子与设计迭代 | [内核生成](kernels.py)、[数值检查](oplab/gate.py)、[调度搜索](tune.py)、[设计实验](experiments/README.md) | 候选程序能否通过数值对照，瓶颈能否通过调度解决 |

[浮点](float/README.md)、[向量](vector/README.md)、[指数函数](exp/README.md) 和 [联合测试](integration/README.md) 分别说明执行单元与组合验证的边界。另可查看[图融合](oplab/graphs.zh-CN.md)、[容量分析](analysis/README.md)和[数值反例](challenge/README.md)。

需要研究合成静态图如何生成核程序时，再看[编译器原型](TOOLCHAIN.zh-CN.md)与[加载器](execute.py)。
