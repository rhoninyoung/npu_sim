# NPU 硅前 ISA V0.3

通用指令集包含 29 条 64 位指令。软件和硬件共享 [字段定义](spec/isa.json)、[汇编器](isa.py)、[C++ 模型](cmodel/model.cpp) 和 [RTL 译码器](rtl/npu_decode.sv)。二进制包用 `npu.v0.3` 标识编码格式和操作语义，实验集群命令采用独立的译码器。

## 启动与状态

一次启动选 FP16 或 BF16，同一数据解释适用于全部核。命令提交之前，加载器提供 16 段 ROM、每段字数、Shared 镜像与块数。不工作核也提交 EXIT。MMA.PANEL 采用全核共同提交。无跨启动的 VLM、ACC、Core SPM 或 token 存活约定。启动间以全部核 EXIT 且外部排空为可见性边界。V0.3 允许在软件预检通过后按核顺序模拟。该性质来自整次启动的所有权检查。

| 对象 | 范围 | 语义 |
|---|---|---|
| PC 与 seq | PC 为 0 到 65535，seq 为 0 到 1048575 | PC 按 64 位字寻址，seq 只对接受的动态指令计数。每核每次启动从 0 开始 |
| Shared `s` | 0 到 65535，且低于镜像长度除以 512 | 16×16 个小端 16 位元素，块内行优先。只读块可多核读。若某核写，其他核在整次启动内不得读写该块 |
| Core `l` | 0 到 16383 | 每核私有 512 B 块，读前必须写入。上限对应每核 8 MiB |
| VLM `v` | 0 到 15 | 每槽 16×16 FP32 数据。逻辑槽是单活跃 warp 分配窗口，物理 VLM 容量另计 |
| ACC `c` | 0 到 7 | 每槽 16×16 FP32，初始无效。MMA.Z 隐式清零 |
| DMA `t` | 0 到 3 | 发射占用，完成置位，WAIT 成功后释放。完成前后都禁止跳过 WAIT 复用 |
| 异常 | 发射中止，排空，报告 | 软件预检负责跨核冲突和权限。C ABI 在临时镜像上执行，失败原镜像不变。硬件没有整片事务回滚，出错后输出作废，由宿主重载 |

## 二进制与汇编

小端无头文件 `c00.bin` 到 `c15.bin`。从高位起依次为 op[63:56]、d[55:48]、a[47:40]、b[39:32]、l[31:16]、s[15:0]。VFIL 用 imm[31:0] 覆盖 l 和 s。未用位必须为 0。汇编使用数字编号、逗号及可选 `#` 注释。表中 op 为十六进制。

| op | 汇编顺序 | 操作 |
|---|---|---|
| 01 / 02 | TDMA_LD t,l,s / TDMA_ST t,l,s | Shared 到 Core 或反向，发射取得源快照，WAIT 后可见。并发访问同一本地块非法。相同 Shared 地址只允许并发读 |
| 03 | WAIT t | 等待已占用 token。空闲 token 触发错误 |
| 10 | LDS v,l | 读 Core，16 位扩展到 FP32 |
| 11 / 12 | STS c,l / VST v,l | 把 ACC 或 VLM 按启动精度舍入并写入 Core |
| 20 / 21 | MMA.Z c,a,b / MMA c,a,b | C 初值为 +0 或原 ACC。先量化两个 VLM 操作数至启动类型，再按 k=0…15 顺序累加 FP32 FMA，右矩阵按 K×N 排列 |
| 22 / 23 | ACC2V v,c / V2ACC c,v | 原样移动 FP32，不含舍入。V2ACC 的第二个操作数位于 a 字段 |
| 30…34 | VADD / VSUB / VMUL / VMAX / VMIN d,a,b | 对应元素进行 FP32 运算 |
| 35…37 | VEXP / VRCP / VRSQRT d,a | 指数，1÷x，先 sqrtf 再以 FP32 求倒数 |
| 38 | VTRANS d,a | 完整 16×16 转置，允许源、目标同槽 |
| 39 / 3A | VRSUM / VRMAX d,a,cols | 每行只归约前 1…16 列。按列序从 +0 或 −∞ 开始，广播至整行 |
| 3B | VFIL d,bits | 按 FP32 位模式填充。1.0 写为 0x3f800000 |
| 3C | VROUND d,a | 按启动精度舍入再扩展，保留融合前的中间数值边界 |
| 3D / 3E | VROW / VCOL d,a | 广播第 0 行到各行，或第 0 列到各列 |
| 3F | VZERO_TAIL d,a,cols | 前 1…16 列保留，其余写 +0 |
| 40 | LOOP repeat,span | 将后续 span 条静态指令总共执行 repeat 次。repeat 为 2…65535，span 为 1…65535。循环头计一次，不允许嵌套、越界或包含 EXIT |
| D8 | MMA.PANEL M,N,K | 全核共同发射纯 GEMM，按 K 递增做 FP32 融合乘加，最终舍入并发布到 Shared |
| FF | EXIT | 必须是唯一末字，不能带未释放 token。等在途计算排空 |

所有指令先取完整源快照。未初始化、保留位非零、范围越界、非法别名、错误控制流均拒绝。循环没有隐式地址自增，适合重复固定指令片段。编译器对变址面板使用展开，过长 ROM 明确报错。

[当前矩阵实现](tile/compute.md) 采用 M16×N16×K16 3D TensorCore。独立的 MMA.Z 或 MMA 最小发射间隔为 1 拍，依赖同一个 ACC 结果的后继最早在 121 拍后取值。该时序用于微架构和调度验证，原有 V0.2 的 28 条指令保持编码和数值次序。

### V0.3 原生 MMA.PANEL

原生顶层复用每核单个 ROM 端口。启动先检查首字与长度，再预读所有第二字，要求恰为 0xff00000000000000。预读地址不表示发射，只有 issued 有效时 PC 才是提交地址。批准后从已锁存的首字和已确认的 EXIT 执行。主机在执行期间保持精度、长度、Shared 容量与 enable 稳定。错误启动保持 fault，重置后才能再次启动。

正常无停顿时，第 0 拍检查票决，第 1 至 6 拍计算容量，第 1 拍同时预读 EXIT，第 7 拍判定，第 8 拍全核发射，第 12 拍首次访问 Shared。命令流水与矩阵流水受同一个推进条件控制，回传队列可在生产端阻塞时继续排空。

`0xD8` 后的 d 字段保留为 0，位 47..32、31..16、15..0 分别编码 M、N、K，单位为元素。精度由启动指定。16 份 ROM 各有相同的两条指令。首字为该集体操作，第二字为 EXIT。它占用全部核，PC 前进后等最后一笔 C 被边缘 Shared 接受才能发射 EXIT。PC、长度或内容不匹配的发射请求不能启动面板读取。合法性检查见[软件预检](panel/isa.py)、[C++](cmodel/model.cpp) 和 [RTL](tile/npu_isa_array.sv)。

```text
MMA.PANEL 512, 512, 512
EXIT
```

A、B、C 从 Shared 逻辑块 0 开始连续排放，均为行主序 16×16 块。M、N 为正的 64 倍数。K 在 1 到 65,535 之间，两输入在 K 方向按 16 补 +0。令 Y=M/64、X=N/64、Q=ceil(K/16)，要求 YX≤256 且 max(Y,X)Q+2YX≤8192。核 z=4i+j 负责块行模 4 为 i、块列模 4 为 j 的 C。每个输出从 +0 开始，K16 之间保留 FP32 部分和，最后以启动精度舍入。内部部分和和结果队列不占用软件可见的 ACC。程序不含跨核部分和归约。

面板大小、环形缓存和回写速率由微架构决定。集体操作期间允许暂用原有 VLM 暂存部分和，退出后不保留 VLM 内容。旧 [D8 独立描述符](spec/panel.json) 使用非零 d 字段，不可当作新 ROM。V0.2 的 AOT 包需要重新编译，避免旧加载器把集体操作交给不支持它的执行器。默认选择、物理布局与测量见[原生 GEMM 验证](../docs/gemm-panels.zh-CN.md)。

## 数值契约与误差

- FP16/BF16 存储采用最接近且中点取偶。NaN 存储统一为 0x7e00 或 0x7fc0。保留次正规数，极值运算传播 NaN。混合 ±0 取大值优先 +0，取小值优先 −0。ReLU 为软件序列，保留输入 −0，严格负数输出 +0。
- 默认 VEXP 为 `exp.host_float`，执行本机 C++ float 重载。候选硬件配置为 `exp.q56.v1`，以 [整数参考](exp/fixed.hpp) 和 [SV](exp/npu_exp.sv) 的范围缩减、16 项表及多项式取整为准。二者共用编码，通过 C ABI 的 `npu_exp_profile()` 区分。应用归档必须同时记录 ABI 与数学配置。候选验收使用逐项输出、负控和连续相消测试，见 [VEXP](exp/README.md)。
- 主机框架可能采用向量化归约、不同的负零约定或数学库。重排了 k、提前窄化、把负零依赖忽略、用平均误差掩盖单点符号变化，都不能视作逐位等价。当前 C-Model 与框架按算例容差比较，调度之间另行要求完整存储逐位相同。
- 静态 DSA 指令不会自动发起 DDR 分页、异常重试、跨核 barrier、地址算术或量化标定。这些都不在本版编码范围。

## C-Model 接口

[npu.h](cmodel/npu.h) 提供 C ABI。用 `npu_abi()` 查询接口版本，用 `npu_exp_profile()` 查询指数运算配置，再调用 `npu_run()` 启动计算。加载器要求程序包声明的 ABI 和 ISA 摘要与当前实现一致。调用者提供可写 RAM、字节数、按核串接的宿主序 uint64_t 数组、总字数、16 个 uint32_t 长度、dtype 编号及可选诊断缓冲区。FP16 为 0，BF16 为 1。返回 0 成功，非零失败。ROM 文件按小端解析。调用方负责真实分配长度、指针有效性及缓冲区不重叠。CLI 的 trace.csv 记录 core、seq、pc、word，effects.csv 记录数据去向和可见性事件，可选参数 `--matrix-trace` 在 matrix.csv 记录每条 MMA.Z 和 MMA 的 256 个 FP32 结果。MMA.PANEL 使用 effects.csv 记录 C 的发布块，shared.bin 仅在启动成功后发布。程序出错可能留下部分诊断日志。

```sh
work=$(mktemp -d)
python3 -m npu.isa asm npu/examples/k16.s "$work/npu-example.bin"
python3 -m npu.isa dis "$work/npu-example.bin" "$work/npu-example.s"
```

[示例](examples/k16.s) 演示两个 K16 步对相同输入累加。执行 `make k16` 可用[示例驱动](examples/k16.py)直接检查结果。CLI 启动仍需 16 个程序。完整启动的生成接口是 `npu.isa.emit_programs`，Python C ABI 驱动是 [Device.launch](runtime.py)。
