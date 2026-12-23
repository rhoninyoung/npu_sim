# NPU 向量执行单元

[npu_vector.sv](npu_vector.sv) 接收完整的 [v0.3 指令字](../spec/isa.json) 和由上层预读的两个 VLM 快照。每条指令处理 16×16 个 FP32 数。16 条通道各负责一行，加减乘可连续送入独立列，行归约按列序反馈。VEXP 由[外层分发器](../integration/npu_exp_dispatch.sv)交给 16 个[指数通道](../exp/README.md)，每块执行 416 拍。其他类别、非法字段或未支持的指令均返回错误。

| 指令 | 执行拍数 | 行为 |
|---|---:|---|
| VADD、VSUB、VMUL | 22 | FP32 逐元素计算，逐次 RNE |
| VMAX、VMIN | 16 | 传播 NaN，混合正负零时最大值取 +0、最小值取 −0 |
| VRCP、VRSQRT | 528、944 | FP32 倒数、先 FP32 平方根再 FP32 倒数 |
| VTRANS、VROW、VCOL | 16 | 转置、广播第 0 行、广播第 0 列，保留源位模式 |
| VFIL、VROUND | 16、48 | 立即数按原位模式填充，或经发射精度 RNE 后扩为 FP32 |
| VZERO_TAIL | 16 | 前 cols 列原样保留，剩余列写 +0 |
| VRSUM、VRMAX | 7×cols、cols | 从 +0 或 −∞ 开始，按列号递增依次运算前 cols 项，结果整行广播 |

## 连接与限制

按 [npu_fp.sv](../float/npu_fp.sv)、[npu_vec_fp.sv](npu_vec_fp.sv)、[npu_vec_sfu.sv](npu_vec_sfu.sv)、[npu_vec_alu.sv](npu_vec_alu.sv)、[npu_vector.sv](npu_vector.sv) 顺序编译。同步低有效复位会丢弃在途运算和未写回结果。

- 在 `in_valid && in_ready` 上升沿一次性锁存 `in_word`、`in_bf16`、`in_a`、`in_b`。低位为第 0 字，字 16r+c 对应第 r 行第 c 列。1 表示 BF16，0 表示 FP16，该位只用于 VROUND。寄存器端口、有效性、别名相关和调度由上层负责。
- 表内拍数从接受之后开始计算。独立单元无阻塞发射间隔为表内拍数加 1。核内 VECTOR 状态还需一拍写回，下一条指令最早在表内拍数加 2 后发射。结果可与下一条命令在同一上升沿分别出队和入队。反压保持输出稳定。仅在 `out_valid && out_ready && !out_illegal` 时可写回 `out_dst` 对应的 `out_data`。错误时结果置零并禁止上层写回。
- RTL 只使用整数逻辑。FP32 乘法采用 24×24 位有效数精确积，按 RNE 处理非规格化和溢出。倒数采用 28 次恢复除法，余数并入粘滞位。平方根分 24 次从 48 位被开方数逐位取根，若整数余数大于截断根即向上舍入。VRSQRT 严格保留两次 FP32 舍入，−0 得 −∞，负有限非零数得规范 NaN。无异常标志、动态舍入模式或 FTZ。
- [倒数单元](npu_vec_sfu.sv) 每拍迭代一位，16 行共用相位。VRCP 每列 33 拍，VRSQRT 在此之前用 26 拍取数、准备和开方。平方根的 FP32 舍入在进入倒数时完成。复位只清控制状态，重新启动会覆盖全部数据寄存器。
- [FP32 加乘](npu_vec_alu.sv) 复用矩阵通路的对齐和舍入函数。独立列在前 6 拍填充流水，随后每拍完成一列。VRSUM 必须先写回前一个 FP32 和，再启动下一列，列间距为 7 拍。VROUND 分三拍窄化、展开和写入。

## 可复现实验

```sh
source npu/env.sh
python3 -B npu/vector/check.py "$(mktemp -d)/npu-vector"
```

脚本从当前源码直接编译 [C-Model](../cmodel/model.cpp) 的 C ABI，不读取旧构建库。C++17 编译器需支持 IEEE `_Float16`。Verilator 执行 `-Wall` 检查，Icarus 执行两组 RTL 仿真。

1. 独立 Python 逐项生成 FP32 预期值。测试覆盖两种发射精度、全部 1–16 列掩码、相消、次正规数、溢出、无穷、负零、NaN、保留位、非法列数、复位冲刷和写回反压。握手后将输入变为未知值，检查源快照。故意翻转首个期望码字的一位，要求检查器在对应位置失败。可用 `--random-per-op` 改变每种指令每种精度的随机块数。
2. 两种精度均另由真实 C ABI 执行 TDMA、WAIT、LDS、向量指令、VST、回存序列，目的寄存器与左输入同号。RTL 结果经实际窄化逻辑后逐位比较 C-Model 的存储结果。C-Model 可能保留内部 NaN 载荷，FP32 算术检查按规范 NaN，比对存储时采用 ISA 规定的规范码字。
3. [sfu_oracle.cpp](sfu_oracle.cpp) 独立用宿主 IEEE 单精度平方根和除法对比倒数、平方根、倒数平方根。覆盖两种 16 位输入扩展后的数值、全部 FP32 指数的正负边界以及 20,000 个随机 FP32 码字，共 155,680 个输入。该检查没有穷举全部 FP32 码字。

`summary.json` 记录指令数、错误拒绝数、结果检查数与源码哈希。`trace.csv` 记录发射时刻、指令、精度、执行和阻塞拍数。`*.bin` 是第 0 核的 C-Model 测试程序，其余 15 核只执行 EXIT。`*.input` 与 `*.shared` 分别为启动前后共享区内容。
