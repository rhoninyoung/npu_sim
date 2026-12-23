# NPU v0.2 指令到 Shared 的数据闭环

[system_tb.sv](system_tb.sv) 把 [顺序发射控制](../rtl/npu_core_ctrl.sv)、[FP16/BF16 矩阵单元](../float/npu_fp_tile.sv) 和 [FP32 向量单元](../vector/npu_vector.sv) 接到同一条指令流。每核读自己的 64 位 ROM，复用同一组硬件实例，按核号 0 至 15 顺序执行。每次换核重新复位控制与算术单元，保留 Shared。启动前必须通过跨核共享地址审计。任意两个核使用同一块时只允许共同读取，这使串行重放具备功能可比性。并行发射和全局取消另由 [16 核控制回归](../rtl/README.md)验证。

## 使用

在仓库根目录运行。需要 Python 3.9+、支持 IEEE `_Float16` 的 C++17 编译器和 Icarus Verilog。脚本也会查找本项目的 .local/tools。结果目录须为空或不存在。

```sh
out=$(mktemp -d)
python3 npu/integration/tests.py "$out/k16"
```

输入程序目录提供 c00.bin 至 c15.bin。输入与期望是长度相同的完整 Shared 镜像，长度为 512 B 的正整数倍，上限 32 MiB。每块含 16×16 个 FP16 或 BF16 元素，按行排列，小端编码。下文引用的 `runs/qualification` 由[联合实验](../../docs/verification.md)生成。

[check.py](check.py) 从源码重新编译 C++17 C-Model，先核对其输出与传入的期望镜像，再启动 Icarus。仿真只加载静态 ROM、各核长度、初始 Shared 与启动精度。所有提交与有效输出均由被测系统生成。程序拒绝、时钟看门狗、运行错误及任意一个字节比对失败都会非零退出。默认路径支持当前 ISA 中除 VEXP 外的 27 条指令，拒绝未支持的程序。

| 证据 | 验收方式 |
|---|---|
| trace.csv | 逐字节匹配 C-Model 的 core、动态 seq、静态 pc 与机器字 |
| effects.csv | 每条命令对应的架构事件和逻辑索引匹配 C-Model，包含 WAIT 发布、槽号及循环次数 |
| matrix.csv、vector.csv | 算术实际写回时刻与第 0 个元素，按发射时的 core、seq 关联。矩阵和向量写回数必须等于各自动态发射数 |
| shared.bin | 比对全部字节，覆盖输入、输出、未修改块、填充区和窄化结果 |
| summary.json | 通过后的动态指令数、DMA 和计算块数、仿真握手计数、源码与输入输出摘要 |

效果日志记录发射时的架构目标。发射与物理写回是两个时点。矩阵与向量 CSV 可定位写回，未逐周期比较所有内部寄存器的位型。

## 数据和时序契约

1. TDMA 接受时冻结一个块和目标索引，合成驱动在 3 至 9 拍后送完成脉冲。控制器登记完成。WAIT 成功接受时才把缓冲区内容写入本地或 Shared，硬件和驱动各自维护 token 并检查一致。LDS、STS 和 VST 在接受时完成转换和访存。
2. MMA.Z 清零种子，MMA 保留指定 FP32 ACC。发射时快照两个 VLM 源，由 16 个计算切片逐 K 更新。输入一次握手传入整个矩阵块，正常推进 121 拍后返回完整的 FP32 ACC。发生输出反压时，所有在途结果和标签一起保持。
3. 向量操作将完整机器字及源槽交给独立 RTL，在输入握手时锁存。矩阵最多有 121 个在途块，向量有一个在途目的槽。矩阵可按序覆盖写入，pending 位阻止提前读取最新值和提前退出，允许独立访存、向量和矩阵指令重叠。只有有效输出被接受时才写回 ACC 或 VLM。
4. [tests.py](tests.py) 用确定性小整数构造两种精度都可精确表示的独立期望，覆盖原位转置、在途 MMA 的源被后继覆盖、累加与清零、LOOP、偏置加法、ReLU、尾列清零、倒数、倒数平方根、行归约和全部 27 条默认指令。另一次只反转 RTL 输入 A[0,0] 的符号位，要求控制轨迹和事件不变且输出块出现差异。比较范围跳过原始输入块，避免只检测到注错本身。

## 结论边界

单核控制、矩阵与向量计算使用实际 RTL。命令连接、寄存器文件、Core/Shared SPM、搬运、反压及完成时序是行为级模型。这里没有实例化自研 Mesh 路由器、物理 SRAM、真实 DMA 总线或 DDR，尚未验证 16 核并行数据通路、时钟域或故障恢复。总 cycles 是 16 次串行仿真的激励拍数之和，不能换算芯片时延或 TOPS。流水级尚未经过目标频率的时序收敛。

## 可选 VEXP 候选

[exp_check.py](exp_check.py) 是独立实验入口，仅用于含 VEXP 的程序。它在结果目录生成 `experimental_tb.sv`，插入[指令分流与 16 行计算](npu_exp_dispatch.sv)和输入输出记录。生成时逐项检查原始测试平台的替换位置，原始模块源码保持不变。该路径依赖 [VEXP 候选](../exp/npu_exp.sv)。只有实验编译会定义 `NPU_EXPERIMENTAL_EXP`，常规 27 条路径不读取候选文件。

```sh
out=$(mktemp -d)
python3 npu/integration/exp_tests.py "$out/special"
f=runs/qualification/kernels/softmax/trial-03
python3 npu/integration/exp_check.py "$f/program" "$f/input.bin" "$f/cmodel/shared.bin" fp16 "$out/softmax"
```

实验分两层报告，避免末端窄化掩盖内部差异。

- `exp.txt` 保存每次 VEXP 实际送入的 256 个 FP32 码字及写回码字。按 core、seq 审计，无遗漏才计算统计。[exp_reference.cpp](exp_reference.cpp) 对同一组输入执行宿主 `std::exp(float)`。双方均为 NaN 时按数值等价处理。对非负有限结果报告编码距离、超过 1 ULP 的数量和最大绝对误差，特殊值另计。假设立即窄化时的码字差异也单独记录。该组数值描述候选与当前宿主实现的偏差，不能证明数学正确舍入。
- `summary.json` 用 `experimental=true` 标识。PASS 只代表观察到的完整程序提交、架构事件和最终 Shared 镜像一致。即使末端全部相同，也要查看 `exp_diagnostics.different_fp32`。最终 Shared 任意一位不同均记录 FAIL，保留 `shared_delta` 样本和真实结果并非零退出。实验不放宽默认程序的精度门槛。

## 相消反例和定点参考路径

一次 Softmax 的输出相同，仍可能掩盖中间结果舍入差异。下面各入口保留原始宿主结果并独立检验修订候选。

```sh
out=$(mktemp -d)
python3 npu/integration/exp_challenge.py "$out/host"
python3 npu/integration/fixed_check.py "$out/fixed"

f=runs/qualification/kernels/softmax/trial-03
python3 npu/integration/exp_check.py "$f/program" "$f/input.bin" "$f/cmodel/shared.bin" fp16 "$out/softmax"
python3 npu/integration/exp_audit.py "$out/softmax" --output "$out/decimal.json"
python3 npu/integration/exp_check.py "$f/program" "$f/input.bin" "$f/cmodel/shared.bin" fp16 "$out/softmax-fixed" --fixed-exp
```

[exp_challenge.py](exp_challenge.py) 取自 FP16 Softmax trial-03 的核 0、动态序号 37、元素 212。输入 0xbe9fe000 对应 −0.312255859375。本机宿主 `std::exp(float)` 返回 0x3f3b56df，候选 RTL 返回相邻的 0x3f3b56de。100 位 Decimal 复核时，数学值在两者之间，距离较小值约 0.4992674 ULP。该样本的最近舍入点是 0x3f3b56de。两者立即窄化时一致。用 VSUB 减去 0x3f3b56df 后，宿主剩余 +0，RTL 剩余 −2⁻²⁴。

| 目标精度 | 宿主相消后存储 | 候选 RTL 存储 | 定点 C-Model 存储 |
|---|---|---|---|
| FP16 | 0x0000 | 0x8001 | 0x8001 |
| BF16 | 0x0000 | 0xb380 | 0xb380 |

反例把输入复制到 256 个元素。宿主路径的两个子运行均须得到 FAIL，外层检查到正确差异才返回 REPRODUCED。此样本依赖宿主数学库，若其他平台的指数实现给出另一结果，需重新确认反例。

[fixed_check.py](fixed_check.py) 复用原指令流和输入，单独用 `-DNPU_FIXED_EXP=1` 编译 C-Model 及算术诊断器，检查 [exp.q56.v1](../exp/fixed.hpp)。要求内层 FP32 VEXP、整块写回、架构事件与控制轨迹全部相符。独立期望直接编码可精确表示的 −2⁻²⁴。该数值结果限于本反例。另用 [dispatch_tb.sv](dispatch_tb.sv) 检查在途复位、输出反压、源快照、非法字段和普通指令交接。独立实验入口传 `--fixed-exp` 可检查其他程序，此时 `exp_diagnostics` 对照定点实现，采用更严格的中间值相等要求。参数后的第三个文件须为预期的完整 Shared 镜像。

[exp_audit.py](exp_audit.py) 可接收一个或多个**宿主参考路径**的实验目录，把实际 VEXP 输入以 Decimal 80 位和 120 位分别求指数，在相邻 binary32 码字之间按最近偶数舍入，要求两个精度一致。对本次 FP16 SwiGLU trial-04、Softmax trial-03、GELU trial-02 的 71,168 个可见元素，RTL 相对 Decimal 有 0 项差异，相对本机宿主有 310 项差异，最大 1 ULP。三组最终 Shared 镜像均一致。以上样本包含重复值，无法推出对全部 binary32 输入的正确舍入保证。

## 16 核并发验收

`make mixed-array` 在新目录构建 Q56 C-Model 和 npu_isa_array。16 核使用同一构建中的矩阵、向量、指数、分 bank 本地存储和 Mesh。测试用两精度对照普通程序的逐核 PC、指令字和完整 Shared，同时运行 D8 边界与非法 ROM。每次向量运算均有可观察的数据依赖或输出。coverage.csv 记录至少一核发生本地冲突的拍数、Mesh 存在等待握手的拍数及异常注入次数。

混合程序依次向正在发射的一核注入非法字，覆盖全核发射和边缘写回两个时刻。检查同拍及随后 48 拍无新发射和写回，复位后重载初始镜像并重新执行。此前已发布的字节由宿主丢弃，硬件不提供事务回滚。跨核地址权限仍靠装载器检查。正常的复位流程要求 enable 保持到完成，重启前同步复位。

此构建将 VEXP 固定为 exp.q56.v1，普通 C-Model 默认 exp.host_float。混合测试要求同一数学配置。每核本地存储缩为 64 块，矩阵与向量可有在途重叠，向量指令使用单个阻塞槽。混合回归将各核 16 种向量指令到紧邻 VST 的发射间隔与 P-Model 核对。访存、Mesh 和 DMA 的整段时序仍是模型估计。仿真不提供宏端口、全宽寄存器布线或频率签核。
