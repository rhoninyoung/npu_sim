# 单核 3D TensorCore 与发射控制

[npu_compute.sv](npu_compute.sv) 实例化 [npu_core_ctrl](../rtl/npu_core_ctrl.sv) 和 [npu_fp_tile](../float/npu_fp_tile.sv)。单核支持 TDMA_LD、TDMA_ST、WAIT、LDS、MMA.Z、MMA、STS、LOOP、EXIT。[原生 16 核顶层](npu_isa_array.sv)还启用 MMA.PANEL，要求 PC0 全核一致并独占到 EXIT。遇到其他指令，即使基础译码器能识别，也会置 fault 并禁止提交。向量通路的独立验证见[集成测试](../integration/README.md)。

## 顶层接入

- 低有效同步复位。每次启动前至少一个上升沿处于复位或 enable=0，下一次启动前外部负责撤销或排空旧 NI 事务。enable 是整次运行的使能，拉低会清除控制状态。words、shared_blocks、bf16 在运行期间保持稳定。
- PC 是本核静态字索引，取指端需组合提供对应的 imem_word。没有独立取指 valid。issue=1 的上升沿代表接受一条命令，采样 decoded、pc、seq。LDS 和 STS 访存期间暂停取指。矩阵指令发射以后，下一拍可发射无依赖的后继指令。halted 在 EXIT 成功接受后置位。
- 外部 NI 在 `issue && (decoded[63:56]==1 || decoded[63:56]==2)` 的上升沿接收任务。token 为 decoded[49:48]，本地块为 decoded[29:16]，Shared 块为 decoded[15:0]。每个空闲 token 都要有接收空间。NI 在数据确实可用于后继访问时只脉冲一次 dma_done[token]。完成事件可在核执行其他指令时到来，经寄存后由 WAIT 释放所有权。
- 本地存储端口采用 `mem_valid && mem_ready` 上升沿握手。mem_addr 为 14 位块号拼接 4 位行号，单位 32 字节。mem_store=0 时同拍取 mem_rdata，mem_store=1 时同拍写 mem_wdata。每行低 16 位是第 0 列。若接同步 RAM，需要外层桥接，把返回数据有效的时刻对齐到读握手。反压不推进地址或写数据。
- fault 包括控制器错误、未支持的指令及计算返回精度不一致。错误保持到撤销使能或复位。外部 NI 的协议错误也须由顶层处理。为避免从 DMA 完成经控制器回到存储仲裁的组合环，已有端口请求不会被本拍新出现的故障组合撤回。发生异常时应丢弃这次运行结果。已接受的局部写入没有回滚机制。

## 执行周期和数据布局

| 操作 | 数据路径 | 后继指令允许发射的条件 |
|---|---|---|
| LDS | 16 次 32 B 读取，各列通过 widen 转换为 FP32，末拍完整写入 VLM | 全部 16 行接受 |
| MMA.Z、MMA | 发射时快照两个完整的 VLM 源，种子为零或最新 ACC。K0 至 K15 依次执行 FP32 FMA | 下一拍可发射独立指令。读取结果最早在发射后第 121 拍 |
| STS | 快照 ACC，逐行通过 narrow 以目标精度 RNE | 全部 16 行接受 |
| 其余已支持命令 | 状态、循环和 DMA token 由核控制器维护 | 命令本身接受后 |

16 个 VLM 槽共 16 KiB，8 个 ACC 槽共 8 KiB。每槽有 16×16 个 FP32 值。每拍最多读取两块完整 VLM，经 FP16 或 BF16 舍入进入流水。结果可与同拍读取同一 ACC 的 MMA 或 STS 直接旁路。

原生 MMA.PANEL 复用同一条流水。周期为 121 时直接反馈，125 或 128 拍时共用第一路 VLM 读口和 LDS 写口，同址先读旧值。活动槽、回写和暂停协议见[面板规格](../../docs/fma-asap7.zh-CN.md)。

有效位、精度和目的槽随数据同步推进。发射后第 121 拍写回。固定顺序的 `MMA.Z` 可在老写尚未提交时定义同一槽。除可旁路的尾级外，全部在途目的槽共同构成 pending 掩码，因此老写回不会提前放行对新值的读取。EXIT 在最后一次有效写回边沿或更晚提交。

## 检查范围

在仓库根目录可独立检查模块。

```sh
src="npu/float/npu_fp.sv npu/float/npu_fp_tile.sv npu/rtl/npu_decode.sv npu/rtl/npu_core_ctrl.sv npu/tile/npu_compute.sv"
printf '%s\n' "$src" | xargs .local/tools/icarus-verilog/13.0/bin/iverilog -g2012 -s npu_compute -tnull
printf '%s\n' "$src" | xargs .local/tools/verilator/5.054/bin/verilator --lint-only -Wall --top-module npu_compute
```

运行 `make tensor` 验证单核、16 核、两种精度、同槽覆盖、累加、旁路、退出排空和全片满流水区间。见[验收记录](../../docs/tensorcore-k16.zh-CN.md)。
