# 编译器原型 · 从静态图到每核程序

本篇只描述合成静态图的编译实验。芯片研发顺序见[项目架构导览](../docs/project-architecture.zh-CN.md)，直接运行汇编和矩阵 RTL 见[独立验证](../docs/verification.md#独立验证指令与矩阵子系统)。

这里有两处用途不同的框架依赖。[数值参考](oracle.py) 使用 PyTorch 计算期望输出，算子搜索可以直接从 `Task` 开始。[图前端](frontend.py) 使用 `torch.export` 提供的图签名和 ATen 节点，只在走图编译路径时参与。已生成的通用程序包可通过 [execute.py](execute.py) 与 C-Model 独立执行。

## V0.3 自动选择

默认编译对单节点、连续 A/B/C、满足容量与对齐约束的纯 mm 生成 16 份相同的 `MMA.PANEL`、`EXIT`。无需指定 target。加载器从程序包重建计划、复核物理布局标记和指令字。显式串行、旧 blocking-gemm 与 streaming-gemm、其他计算图沿用原有程序生成器。旧包应按新 ISA 重新编译。调用及限制见[原生 GEMM](../docs/native-gemm.zh-CN.md)。

## 输入到程序

```mermaid
flowchart TD
  A["合成模型与张量"] --> B["torch.export · 静态 ATen 图"]
  B --> C["前端 · dtype / shape / 属性检查"]
  C --> D["SSA · 单一赋值与使用计数"]
  D --> E["融合与舍入边界"]
  E --> F["Shared 生存期与输出独占"]
  F --> G["分块 · 分核 · VLM / ACC / DMA 调度"]
  G --> N["候选核程序 · 合法性检查"]
  N --> O["C-Model 与独立参考对照"]
  O -->|通过| P["估算成本与选择调度"]
  P --> H["16 份汇编与 ROM · 清单与参数"]
  H --> I["加载器 · 重新检查程序 / 地址 / 完整性"]
  I --> J["C-Model · 图级逐次启动"]
  I --> K["可选功能 RTL · 逐核复用与镜像核对"]
  H --> L["指令时序与可选网络反馈"]
  J --> M["数值 / 流量 / 停顿 / 最终输出裁决"]
  K --> M
  L --> M
  M -. 调整实现或拒绝候选 .-> G
```

### 框架与后端

| 阶段 | 已实装 | 合同或输出 |
|---|---|---|
| 导出 | [demo.py](demo.py) 执行 torch.export.export、save、load，先复核导出模块 | 固定种子、CPU 合成 FP16/BF16 张量和合成参数，保存 synthetic.pt2。无真实权重 |
| 前端 | [frontend.py](frontend.py) 读取图签名、常量、weight、buffer、ATen 重载和每节点元数据 | 单精度族、静态非空一维或二维；未知调用、动态形状、改变状态、非张量结果、非末轴归约等明确拒绝 |
| SSA | [ir.py](ir.py) 先校验定义顺序和每个算子的形状，再做单消费者融合、无用节点删除 | before.json、graph.json、graph.txt 及 manifest.optimizations。多消费者、中间输出和残差引用必须保留 |
| 放置 | 所有输入预驻留，按最后一次使用释放位置，按地址从低到高找连续空段 | 每个张量的 base、blocks、first、last。生产者与同次启动输入不重叠，所有图输出保持到图结束。地址超 32 MiB 失败 |
| 生成与选择 | [kernels.py](kernels.py)、[tune.py](tune.py) 发射 tile 指令并检查每核初始化、端口令牌与输出覆盖 | 使用合成样本逐候选检查 C-Model 数值，通过后再计成本。示例另用整图输入检查最终结果 |
| 部署包 | [compiler.py](compiler.py) 写每次启动的 16 对 .s / .bin、选择记录、常量和清单 | manifest.json 声明 ABI、ISA 摘要、输入顺序、常量散列、图散列、布局、计划、ROM 散列及代理成本 |
| 运行 | [execute.py](execute.py) 只依赖 Python 标准库、包内验收代码与 libnpu | 重新计算形状、放置和合法指令，核对实际字节，顺序启动 C ABI。result.json 给出数学配置、输出顺序、形状与摘要。无主机算子回退 |
| 验证 | [rtl_graph.py](rtl_graph.py) 将每次 RTL 最终 Shared 作为下次实际输入 | 与独立主机运行保存的每次输入与输出逐字节比对。 [review.py](review.py) 另核对 ROM、Mesh 收敛、计算/发射轨迹及最终结果 |

固定数据布局为行优先的 16×16 块，块内元素也行优先。形状 M×N 的字节数为 `ceil(M/16) × ceil(N/16) × 512`。末行和末列以正零补齐，向量 [D] 在第 0 行。输入文件名与顺序以清单为准，序号包含常量，可能从 input009.bin 等编号开始。host 用 [pack_tensor / read_tensor](oracle.py) 完成打包或解包。只处理可信的本地导出包，SHA-256 用于发现漂移，不能代替签名。运行时为验收会重新生成同计划的指令，修改生成算法后应重新编译包。

### 可用算子与融合

- 二维 mm、matmul、linear，按需在片上转置权重，支持单行 GEMV、K 尾块、偏置和部分激活。1×1、1×2、2×1、2×2、2×4、4×2、1×4、4×1 输出面板受尺寸及 ACC 数限制。
- 同形状二元加、减、乘、极值，第二输入支持行向量和部分列广播。标量乘以及标量加减保留框架要求的标量精度。转置、复制、负号、ReLU、SiLU、Sigmoid、tanh、exp、reciprocal、rsqrt 和 GELU 的 tanh 近似模式。
- 二维末轴归约，sum、mean 与 amax 需 keepdim=True。Softmax 采用先求最大值、减最大值、指数、求和、乘倒数。每列组按有效列数截断，最多 8 个输入块可保留在 VLM，长行从 Core SPM 重读。LayerNorm 以首列为锚点，RMSNorm 对极大 BF16 输入缩放。前端对 normalized_shape、权重与 bias 有明确约束。
- 单消费者 mm 加行偏置再 ReLU，linear 接 ReLU 或 SiLU，SiLU 与逐元素乘生成 SwiGLU，右操作数转置折叠到 linear。每次声明的中间类型舍入必须保留。显式 mm 后加 bias 与框架 linear 的累加边界有差别。
- `--attention` 允许 QKᵀ、标量缩放和 Softmax 在单次启动中完成。键长度限 128，最多 8 个 ACC 槽。QK 完成后写到 VLM，再做两次显式 VROUND 和行归约。概率输出仍可供多个消费者使用。后续乘 V 保留为一次独立矩阵乘。Decode 的 KV 是外部显式输入，本版没有增量写缓存。

缺口包括多头批处理、动态 shape、通用卷积、原生 SDPA、因果掩码、稀疏/量化路径、通用转置/视图别名、任意广播、片外分块和大图分段加载。输入含别名时以实际导出图为准。未提供通用 PyTorch 后端或生产级编译器兼容保证。未知算子不会改到 CPU 执行。

## 如何选择调度

编译器先保留串行方案，在固定输入布局、数值顺序和输出精度下枚举窗口大小、输出面板、核分配和写回批量。按程序字节去重。每个候选先验证初始化、访问范围、覆盖和依赖，再通过 [NumericGate](oplab/gate.py) 用两个种子对照 C-Model 与独立参考，检查输出区之外的字节未被改写。只有通过的程序才进入[快速估算](tune.py)或[矩阵逐周期筛选](tile/target.py)。

| 编译目标 | 支持范围 | 选择依据 |
|---|---|---|
| `explore` | 通用静态图 | [资源和链路估算](sim/replay.py)，可另做外部网络回放 |
| `blocking-gemm` | 并发矩阵顶层可接收的单个 mm | [逐拍调度](tile/target.py)，保留原目标名。LDS/STS 阻塞取指，矩阵按 16 级流水与 ACC 依赖调度 |
| `streaming-gemm` | 同一矩阵顶层上的集中与提前写回候选 | [交错操作数和写回](tile/stream.py)，仍使用通用指令 |

[D6](experiments/gemm/aot.py) 和 [D7](experiments/gemm_cost/compile.py) 是独立的实验后端，复用静态图解析和逻辑布局，要求单个合规 mm。它们生成集群描述符，使用专用输入布局与译码器。`streaming-gemm` 则只改变通用核程序的调度。

## 数值验收的边界

默认主机参考使用 PyTorch FP32 计算或指定的目标类型舍入，最终与 FP16 的 atol=0.001、rtol=0.002 或 BF16 的 atol=0.008、rtol=0.016 比较。非有限样本在普通基准中拒绝，在独立定向测试中逐类检查。128³ 整数域、程序调度之间的完整镜像、同一程序的 RTL 写回另做严格核对。这些门槛用于合成样本。应用验收需要另设误差预算。

已知差异包括 FP32 归约相消、向量化 ReLU 和极值的负零选择、稳定化 SiLU 与宿主溢出行为。举例来说，按顺序对 FP16 的 65504、14 个 0.0015、−65504 累加时，小项可能全部消失。PyTorch 后端改变归约树会得到不同结果。C-Model 忠实执行已声明序列，复用到模型前应验证其误差是否可接受。

## 合成 BF16 模块的编译示例

[Block.forward](demo.py) 的输入是 37×32，单头注意力后接带残差的门控 MLP，隐层宽度 53。种子为 `20261219`。四种方案使用同一组输入和参数。两个输出分别为 37×32 的残差结果与 37×37 的注意力概率。

| 方案 | 主要改动 | 启动次数 | 片上 DMA 字节 | 快速估算周期 | 含网络反馈的估算周期 |
|---|---|---:|---:|---:|---:|
| serial | 保守调度，无图融合 | 18 | 287,232 | 18,204 | 18,192 |
| scheduled | 只改变调度 | 18 | 287,232 | 12,569 | 12,555 |
| fused | 折叠 K 转置，合并 SiLU 与乘法 | 16 | 268,800 | 11,786 | 11,768 |
| attention | 再合并 QKᵀ、缩放与 Softmax | 14 | 244,224 | 11,138 | 11,127 |

表中为 V0.3 的 121 拍矩阵流水，使用默认 exp.host_float 配置重新编译。前两行的字节数相同，调度改变了等待和重叠。后两行减少了跨启动的中间张量读写。四种方案的最终输出逐位一致。两列周期都按启动顺序累加，未含主机、DDR 和实际芯片时钟。这里的 `serial` 指保守内核调度，仍然可以分给多个核。

```text
k000       RMSNorm
k001–002   Q、K 投影
k003       score_softmax  →  概率 P 同时保留为图输出
k004–007   V 投影 → P × V → 输出投影 → 残差加
k008–013   RMSNorm → Gate、Up 投影 → SwiGLU → Down 投影 → 残差加
```

### k003 如何分给三个核

[融合规则](ir.py) 要求中间分数和缩放值只有一个消费者，键长度最多 128。原因在 [score_softmax](kernels.py) 的实现。一个核负责完整的行组，每 16 列需要一个 ACC，8 个 ACC 最多保存 128 列。后面的 `P × V` 仍是单独一次启动。

| 核 | 有效输出行（从 0 开始） | Q 所在 Shared 块 | 各核都读的 K 块 | 写回 P 的块 |
|---|---|---|---|---|
| C00 | 0–15 | 54–55 | 60–65 | 66–68 |
| C04 | 16–31 | 56–57 | 60–65 | 69–71 |
| C08 | 32–36 | 58–59 | 60–65 | 72–74 |

37 行分成 3 组，`grid` 映射选中第一列的 3 个核，其余 13 个核只执行 `EXIT`。每个工作核读 2 块 Q 和 6 块 K，写 3 块 P。共 24 次读和 9 次写，占 16,896 B。最后一组只有 5 行有效，最右列块也只有 5 列参与归约。

看 C00 的汇编，先用 `TDMA_LD / WAIT / LDS` 取数，用 `VTRANS` 在核内转置 K。沿宽度 32 做两轮 K16，分别用 `MMA.Z` 和 `MMA`。再用 `ACC2V` 取出部分和，缩放前后各做一次 `VROUND`。最后执行行最大值、减最大值、指数、行求和、倒数和乘法，通过 `VST / TDMA_ST / WAIT` 发布概率。

旧版示例归档位于 `runs/qualification/graphs/block-bf16/`。先读 `summary.json`，再进 `attention/aot/` 看 `before.json`、`graph.json`、`manifest.json`、`k003/selection.json` 和 `k003/program/c00.s`。对应的启动前后镜像在 `attention/result/k003.in` 与 `k003.out`，功能 RTL 的实际写回在 `runs/qualification/rtl-block-bf16/k003/shared.bin`。

在项目根目录运行 `make setup`、`make test`、`make demo`。默认示例给出快速估算。已有兼容的外部网络仿真器时，可按[验证指南](../docs/verification.md)配置 `NPU_MESHSIM`，再运行以下命令复现两列估算。

```sh
source npu/env.sh
out=$(mktemp -d)
"$NPU_PYTHON" -m npu.demo "$out/block" --model block --dtype bf16 --mesh "$NPU_MESHSIM"
echo "$out/block/summary.json"
```

### 旧 D8 面板调度实验

[显式转换](panel/lower.py)从已通过数值检查的纯矩阵乘 ROM 生成一条集群命令，在独立的面板入口执行。它不改变默认编译目标。适用形状、物理布局、补零策略和回归结果见[基础 GEMM 记录](../docs/panel-gemm.zh-CN.md)。
