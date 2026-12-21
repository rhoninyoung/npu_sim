# NPU 源码导览

从[项目入口](../README.md)运行示例。建议沿着同一份计算图依次检查下面四层。

| 层次 | 入口 | 要回答的问题 |
|---|---|---|
| 软件语义 | [指令集](ISA.zh-CN.md)、[合法性](machine.py)、[功能模型](cmodel/model.cpp) | 合法程序能够读写哪些地址，在哪一步舍入 |
| 程序生成 | [编译流程](TOOLCHAIN.zh-CN.md)、[搜索](tune.py)、[运行时](execute.py) | 如何分核、复用输入、分配临时空间 |
| 硬件 | [架构](ARCHITECTURE.zh-CN.md)、[控制](rtl/README.md)、[计算核](tile/README.md)、[网络](fabric/README.md) | 指令什么时候能发射，结果什么时候可见 |
| 验证与探索 | [验证指南](../docs/verification.md)、[时序](sim/README.md)、[实验](experiments/README.md) | 功能是否相同，性能差异来自哪里 |

[浮点](float/README.md)、[向量](vector/README.md)、[指数函数](exp/README.md) 和 [联合测试](integration/README.md) 分别说明执行单元与组合验证的边界。另可查看[图融合](oplab/graphs.zh-CN.md)、[容量分析](analysis/README.md)和[数值反例](challenge/README.md)。
