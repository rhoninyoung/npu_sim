# 端到端 GEMM RTL · 一个或十六个核

[npu_array.sv](npu_array.sv) 在同一顶层实例化 1 个或 16 个计算核、3 张 6×6 XY 网络和 8 个 Shared 控制端。16 核配置使用 16 个真实控制器、16 个独立的浮点阵列、16 份本地存储与 16 个网络接口。每核是一套 M16×N16×K16 3D TensorCore，16 个 K 切片可同时更新不同矩阵块，满载为 4,096 MAC/拍。ROM 和 Shared 数组由 [array_tb.sv](array_tb.sv) 在外部提供。核之间只交换片上网络的请求、数据与应答。

[D8 双模式顶层](../panel/panel_array.sv) 给同一个 npu_array 增加显式的面板入口。通用 ROM 测试将该入口关闭。面板启动时，普通核控制器停用，打包操作数和 FP32 反馈进入原有 npu_fp_tile。两种模式、硬件配置及互斥条件见[验证记录](../../docs/panel-gemm.zh-CN.md)。

[V0.3 原生顶层](npu_isa_array.sv) 取普通 ROM 自动区分上述 9 条指令和第 10 条 `MMA.PANEL`，由 `make isa-gemm` 检验。独立 D8 测试端口只用于前一版对照。参见[原生矩阵回归](../../docs/fma-asap7.zh-CN.md)。

## 计算与完成

1. [核控制器](npu_compute.sv) 取指，真实提交 TDMA_LD 时把命令写入 [NI](../fabric/npu_ni.sv)。读请求只包含块号、源、目的和 token。Shared 按 XOR8 取片，连续输出 4 个 128 B 数据拍。
2. [核顶层](npu_tile.sv) 保留一个读返回缓冲。每个 128 B 数据拍需依次提交四个 32 B 分段。最后一个数据拍先由 NI 检查，直到最后一次本地写入握手才给控制器完成。WAIT 之前目标块仍受排他保护。
3. [本地存储](local.md) 按地址低四位选 16 个 bank。每 bank 每周期只启动一次 32 B 访问。计算读写、DMA 返回写和 DMA 送出读按 bank 轮转仲裁。读需下一拍返回，同一客户不能重复申请。不同 bank 可并行。
4. LDS 按 16 行读入 512 B，解码到 8192 位 FP32 槽。MMA.Z 或 MMA 在一个发射边沿读取两块 VLM 并进入 K16 流水。STS 将 FP32 ACC 舍入并按行写回本地存储。写 DMA 主动从本地收集 4×32 B，凑齐每一个 128 B 后才能发往共享端。写响应必须在共享端接受最后一拍后发出。
5. 全体核 EXIT 后检查所有 NI、存储端、打包缓冲和 108 个路由器输入队列为空。再等待四拍验证没有额外提交、传送或存储。最终 256 KiB Shared 镜像全部比较，未分配区域填充独立哨兵。

## 验证与复跑

```sh
source npu/env.sh
s=$(mktemp -d)
python3 npu/tile/check.py "$s/array1" --cores 1
python3 npu/tile/check.py "$s/array16" --cores 16
"$NPU_PYTHON" -m npu.tile.aot "$s"
```

每种配置运行可由整数点积独立验证的 FP16 与 BF16。指定 `--square128` 可额外载入合成矩阵程序。[aot.py](aot.py) 用 torch.export 编译两个含非整数输入的 64×48 乘 48×64 图，并逐位核对 C-Model 与 RTL 的整个 Shared 输出。

全套回归另执行 [compare.py](compare.py)，以 core、seq、pc、word 关联 RTL 和指令模型的每次发射。paired.csv 的 previous_body 是上一条指令按最早可能完成计算的阻塞拍数。LDS 至少 32 拍，STS 至少 16 拍，矩阵指令最小发射间隔 1 拍，只有依赖与排空会额外等待矩阵结果。额外间隔只归入有观测依据的类别。内存访问紧跟 WAIT 边界时，不能凭发射轨迹分摊为纯 SRAM 竞争或纯 DMA 等待。

## 边界

- 支持 TDMA_LD、TDMA_ST、WAIT、LDS、STS、MMA.Z、MMA、LOOP、EXIT。完整 29 条功能见 [C-Model](../ISA.zh-CN.md)，向量与 SFU 联合指令另见 [单实例复用测试](../integration/README.md)。
- 核前端在 LDS、STS 期间阻塞，已发射的矩阵运算与 NI 可继续推进。此处使用简化的稳定 enable 和复位协议，未把独立的集群异常取消与重发逻辑接入此顶层。
- 仿真数据配置为每核 64 个本地块即 32 KiB，Shared 512 个块即 256 KiB，每核 ROM 上限 256 字。地址仍是 ISA 的块地址，使用范围在启动时检查。此结果不能验证大容量宏的面积、时序和修复。
- 单同步时钟、理想外部 ROM、行为 Shared 数组。VLM 和 ACC 使用逻辑槽。没有 AXI VIP、完整主机、DDR、CDC、ECC、物理综合或 STA。check.py 仍可用 Icarus 运行两个规模。make tensor 对单核使用 Icarus，对 16 核使用 Verilator 编译同一份 SystemVerilog 测试平台。
- RTL 仿真边沿和 BookSim2 联合模型采用不同的发射、存储、网络及执行契约。两者可核对同一程序与流量，但不可把边沿差值解释为性能模型相对量产芯片的预测误差。

## 逐周期预测与交叉验证

[cycles.py](cycles.py) 只读取核程序与容量，不读仿真波形、输入数值或结果表。取指按最早可用边沿，每核维护 8 个 ACC 最新写入的可见时刻，矩阵从发射到旁路写回固定为 121 拍。LDS、STS 每个客户独立发起 16 次 32 B 访问。模型维护每个 bank 的轮转优先级、同步读返回、分段宽度转换、令牌发送位置、三张网络每个输入的 2 项队列和每个输出的轮转状态。末拍返回写入本地之后，下一边沿才允许 WAIT 提交。

```sh
python3 -m npu.tile.cycles runs/qualification/array16/square128/program "$(mktemp -d)/predict" --blocks 192
```

[correlate.py](correlate.py) 写完预测再加载实际发射记录，比对每次的时刻、核号、动态序号和 PC，另比对矩阵写回时刻、目的槽、121 级有效位和全程的握手数、竞争核周期和并行握手核周期。它不计算数据，数据由 C-Model、独立数学参考和真实 RTL 输出检查。只适用于已校验的 GEMM 指令、无外部注入停顿、连续读出 ROM、当前流水内核和网络结构。没有建模主机加载或 AXI。通过覆盖内的精确对照不能替代对更多工作负载、异常和未来结构变化的验证。

[rerank.py](rerank.py) 对相同的测试镜像和同一个 Icarus 展开文件运行不同程序，比较候选程序与固定网格分核方案。[search.py](search.py) 再用逐周期模型产生新候选。实际二进制和调度依据均留在各次运行的目录。VCS 工具准备和本机日志检查见 [package.py](package.py)，没有用 Icarus 替代 VCS 的通过状态。


## 调度边界和防止误判

[提前写回实验](early.py) 沿用同一个 array.vvp，不改任何 RTL。128³ 的两个矩阵输入与对照程序逐字节相同。另在 128×97 乘 97×128 的 BF16 样本上比较集中写回和提前写回两种策略。`streaming-gemm` 允许两类候选，按周期重排后可能选回集中写回。两者使用相同的 K16 补零次序及输入存储布局。查看 [生成器](stream.py) 和 [编译入口](../compiler.py)。

比对时校验每个程序的 SHA-256、每条实际发射的字、输入、目标值和实际输出。关键核按最晚退出、核号最小选择。固定开销为发射、LDS 和 STS 的最少服务拍。矩阵项只统计因数据依赖或退出排空而暴露的等待。额外间隔按 WAIT 所在令牌区分读与写，访存紧邻 WAIT 时另记 ambiguous。各项必须精确加回总周期。模型和测试台的默认看门狗都是 12,000 拍。超过此值需要在两侧一起修改并重新验证。超过看门狗不代表 ISA 非法。
