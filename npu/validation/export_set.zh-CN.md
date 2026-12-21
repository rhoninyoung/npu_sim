# 独立 PyTorch 持久图验收集

[export_set.py](export_set.py) 只依赖 PyTorch 和 Python 标准库。在 PyTorch 2.8.0 CPU 上使用 `torch.export.export(..., strict=True)` 捕获并保存静态图。所有输入均为合成数据，参数作为普通输入传入。验收集不依赖已有图表示、指令生成器或模拟器。

## 复跑

在仓库根目录使用以下命令生成并验证样本。单独执行脚本不会导入项目其他 Python 模块。

```sh
source npu/env.sh
"$NPU_PYTHON" npu/validation/export_set.py
"$NPU_PYTHON" npu/validation/export_set.py --verify
```

新建另一套样本时使用单独目录。生成程序不会覆盖已有目录。

```sh
"$NPU_PYTHON" npu/validation/export_set.py runs/operators/export-rerun
"$NPU_PYTHON" npu/validation/export_set.py runs/operators/export-rerun --verify
```

默认目录为 `runs/operators/export`。先运行不带 `--verify` 的生成命令，再对同一目录做独立核对。

## 输入、输出与操作

每张图各有 FP16 和 BF16 一份。二进制按表中顺序从 `input0.bin`、`expected0.bin` 起编号，使用行主序、小端、连续 16 位原始数据，无文件头和补零。BF16 文件保留 BF16 原始码字。每个图内所有输入、输出都采用同一精度。归一化的 normalized_shape 为 `[63]`，ε 为 10⁻⁵。

| 名称 | 输入顺序与形状 | 运算节点 target | 返回顺序 |
|---|---|---|---|
| residual_rms_norm | X、skip 各 257×63，gamma 长 63 | `aten.add.Tensor` → `aten.rms_norm.default` | y |
| residual_layer_norm | X、skip 各 257×63，gamma、beta 各长 63 | `aten.add.Tensor` → `aten.layer_norm.default` | y |
| mm_bias_gelu_tanh | A 为 113×63，B 为 63×119，bias 长 119 | `aten.matmul.default` → `aten.add.Tensor` → `aten.gelu.default` | y |
| shared_rms | X、skip 各 257×63，gamma 长 63 | `aten.add.Tensor` → `aten.rms_norm.default` | y，X+skip |

RMSNorm 的 ε 显式保留在参数中。LayerNorm 的 ε 与 ATen 默认值相等，捕获结果省略该参数。GELU 的关键字为 `approximate="tanh"`。shared_rms 只有一个加法节点。验证程序检查该节点同时作为 RMSNorm 输入和返回元组的第二项，并验证第二项与原生 X+skip 逐位一致。

## 独立验收边界

捕获种子为 740100–740107，测试种子为 818700–818707。生成脚本验证每一项测试输入都与捕获样例不同。参考值使用原始低精度输入直接调用原生 PyTorch eager，未在人为指定的位置插入 FP32 转换。生成时先保存文件，再重新加载每个 `.pt2`，使用从磁盘解析的测试输入运行 `ep.module()`，逐位核对原始 eager、重载结果和参考文件。另一次独立进程的 `--verify` 已验证 8 张静态持久图、26 份测试输入、10 份参考输出。

验收结论只覆盖这批 PyTorch CPU 静态图的持久化、输入隔离及输出一致性。未评估动态维度、实际权重、编译后误差、设备性能或芯片执行。
