# 图融合样例与数值验收

[graphs.py](graphs.py) 的 `cases()` 返回三张图，每张分别使用 FP16、BF16。图中参数视为普通输入。每个步骤的输出编号为输入个数加步骤下标，末步是图输出。各调度复用相同初始 Shared 镜像和输出地址，串行中间区在融合版本中仍保留空间以便逐字节检查。

| 图名 | 输入形状 | 串行对照 | 融合 |
|---|---|---|---|
| `residual_rms_norm` | X、R 各 257×63，γ 长 63 | Add → RMSNorm，2 次启动 | 1 次启动 |
| `residual_layer_norm` | X、R 各 257×63，γ、β 长 63 | Add → LayerNorm，2 次启动 | 1 次启动 |
| `mm_bias_gelu_tanh` | X 为 113×63，W 为 63×119，偏置长 119 | MM → Add → GELU，3 次启动 | 1 次启动 |

## 图的数值约定

每个图节点之间都保留发射精度的舍入。令 Q 表示 FP16 或 BF16 的 RNE，归一化的输入是 Q(X+R)，平方、统计量及仿射运算使用 FP32，ε=10⁻⁵。LayerNorm 按最后一维求总体方差。矩阵图依次计算 Q(XW)、Q(Q(XW)+bias)，最后使用 GELU 的 tanh 近似并窄化。融合通过 VROUND 保留原节点间的窄化，不向 Shared 写入中间结果。

PyTorch 对照从实际量化输入构造，直接调用 FP32 矩阵乘法、`F.gelu(approximate="tanh")`、`F.rms_norm` 与 `F.layer_norm`。归一化样例包括精确相消、常量行、近常量行。图中最后一个输入块、输出块以及矩阵 K 的尾部均不整齐。输入填充 +0，行归约仅使用有效列。输出写回前清空越界列和行。

## 指令调度

- `serial` 为每个节点独立生成 16 核程序并逐次启动。每个基本算子都采用单令牌、单输出块的保守调度。图融合与调度变化可分别通过 `fused_scalar_dma` 及其余候选比较。
- `fused_scalar_dma` 在一个启动内完成整张图。每次仅发出一次搬运并等待，矩阵每次处理一个输出块。归一化由一核持有完整的 16 行，最多 8 个列块留在 V0–V7。中间和直接在 VLM 中完成统计、归一化和仿射变换。RMSNorm 先按行最大绝对值选择缩放，LayerNorm 先减每行首项以降低大偏置影响。
- 归一化的 `fused_prefetch4` 将输入和参数使用四令牌轮换预取，输出最多四块并发写回。`fused_param_cache` 还将每核 γ、β 预载入 Core SPM 的 16 号及后续块。17 个行块按序分配到 16 核，仅第 0 核会再次使用参数，因此该候选并不保证更快。
- 矩阵的 `fused_m1n2` 在两个输出列块间复用 X，`fused_m2n1` 在两个行块间复用 W，`fused_m2n2` 同时复用两者。各自采用行序、列序、4×4 网格分配，最多占用四个 ACC。每个输出仍按 K 递增串行更新。激活函数使用 V10–V13，偏置块在低编号 VLM 广播后复用。各候选允许四个在途读和两个或四个在途写，开始复用令牌前均执行 WAIT。

## 复现

从仓库根目录运行，第二次回归需要已编译的 Q56 C-Model 动态库。

```sh
source npu/env.sh
cmake -S npu -B build-q56 -DCMAKE_BUILD_TYPE=Release -DMESH16_FIXED_EXP=ON -DPython3_EXECUTABLE="$NPU_PYTHON"
cmake --build build-q56
suffix=so
if [ "$(uname)" = Darwin ]; then suffix=dylib; fi
"$NPU_PYTHON" -m npu.oplab.graph_check runs/operators/graph-dev/host
"$NPU_PYTHON" -m npu.oplab.graph_check runs/operators/graph-dev/q56 \
  --library "build-q56/libnpu.$suffix"
```

[graph_check.py](graph_check.py) 使用随机种子 2026、8913。每种指数实现共 52 次候选测试、68 次正常启动和 12 次单独的负控启动。初始输出和中间区填入 NaN 以检测漏写。逐启动检查原始输入不被修改，逐候选检查结果有限、填充位全零、程序指纹唯一。融合结果与串行对照的物理输出区逐字节相同，融合未改写中间区。额外负控删除融合程序的 VROUND，在实跑中每例产生 3,385–5,581 个码字差异。

| 精度 | 绝对容差 | 相对容差 | 实测最大绝对误差 |
|---|---:|---:|---:|
| FP16 | 0.001 | 0.002 | 0.00048828125 |
| BF16 | 0.008 | 0.016 | 0.00390625 |

容差采用项目 `npu.oracle.judge`，对每项判断绝对误差 ≤ 绝对容差 + 相对容差 × 参考值绝对值。两种指数实现的 `cases.json` 可逐字节比较，其中记录程序、输入和输出哈希以及逐例误差。该结论限定上述有限合成样本。测试只执行 C-Model 数值回归，未推断周期、性能收益或硬件可用性。
