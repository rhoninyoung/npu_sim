# 单核阻塞式矩阵执行器

[m16_compute.sv](m16_compute.sv) 实例化 [m16_core_ctrl](../rtl/m16_core_ctrl.sv) 和 [mesh16_fp_tile](../float/mesh16_fp_tile.sv)。单核支持 TDMA_LD、TDMA_ST、WAIT、LDS、MMA.Z、MMA、STS、LOOP、EXIT。遇到其他指令，即使基础译码器能识别，也会置 fault 并禁止提交。向量通路的独立验证见[集成测试](../integration/README.md)。

## 顶层接入

- 低有效同步复位。每次启动前至少一个上升沿处于复位或 enable=0，下一次启动前外部负责撤销或排空旧 NI 事务。enable 是整次运行的使能，拉低会清除控制状态。words、shared_blocks、bf16 在运行期间保持稳定。
- PC 是本核静态字索引，取指端需组合提供对应的 imem_word。没有独立取指 valid。issue=1 的上升沿代表接受一条命令，采样 decoded、pc、seq。多周期命令一经接受，PC 可提前指向下一条指令，操作结束前不会接受后继命令。halted 在 EXIT 成功接受后置位。
- 外部 NI 在 `issue && (decoded[63:56]==1 || decoded[63:56]==2)` 的上升沿接收任务。token 为 decoded[49:48]，本地块为 decoded[29:16]，Shared 块为 decoded[15:0]。每个空闲 token 都要有接收空间。NI 在数据确实可用于后继访问时只脉冲一次 dma_done[token]。完成事件可在核执行其他指令时到来，经寄存后由 WAIT 释放所有权。
- 本地存储端口采用 `mem_valid && mem_ready` 上升沿握手。mem_addr 为 14 位块号拼接 4 位行号，单位 32 字节。mem_store=0 时同拍取 mem_rdata，mem_store=1 时同拍写 mem_wdata。每行低 16 位是第 0 列。若接同步 RAM，需要外层桥接，把返回数据有效的时刻对齐到读握手。反压不推进地址或写数据。
- fault 包括控制器错误、未支持的指令及计算返回精度不一致。错误保持到撤销使能或复位。外部 NI 的协议错误也须由顶层处理。为避免从 DMA 完成经控制器回到存储仲裁的组合环，已有端口请求不会被本拍新出现的故障组合撤回。发生异常时应丢弃这次运行结果。已接受的局部写入没有回滚机制。

## 执行周期和数据布局

| 操作 | 数据路径 | 后继指令允许发射的条件 |
|---|---|---|
| LDS | 16 次 32 B 读取，各列通过 widen 转换为 FP32，末拍完整写入 VLM | 全部 16 行接受 |
| MMA.Z、MMA | 快照 A、B 和清零或已保存的 FP32 ACC。按 K 递增输入 A 的列及 B 的行 | 16 次外积输入握手并完成一次 FP32 写回 |
| STS | 快照 ACC，逐行通过 narrow 以目标精度 RNE | 全部 16 行接受 |
| 其余已支持命令 | 状态、循环和 DMA token 由核控制器维护 | 命令本身接受后 |

16 个 VLM 槽共 16 KiB，8 个 ACC 槽共 8 KiB，均为 16×16 的 FP32 逻辑槽，另有快照与拼接寄存器。槽内容本身不清零，复位清除访问有效位，防止跨启动读取旧槽。加载及计算写回期间暂停新取指，因此 pending 输入可接零。K_PAR=1 按时序复用 256 个 FMA，16 个 K 更新组成完整 M16×N16×K16 运算。每条 MMA 为 4,096 次逻辑 FMA。该原型不承诺一拍完成整条指令。

## 检查范围

在仓库根目录可独立检查模块。

```sh
src="npu/float/mesh16_fp.sv npu/float/mesh16_fp_tile.sv npu/rtl/m16_decode.sv npu/rtl/m16_core_ctrl.sv npu/tile/m16_compute.sv"
printf '%s\n' "$src" | xargs .local/tools/icarus-verilog/13.0/bin/iverilog -g2012 -s m16_compute -tnull
printf '%s\n' "$src" | xargs .local/tools/verilator/5.054/bin/verilator --lint-only -Wall --top-module m16_compute
```

独立调试时用临时 Icarus 驱动测试两种精度。本地块 16383 和 16382 经 LDS 取到 v15、v14，ACC7 做一次 MMA.Z 和两次循环 MMA，写回块 16381。A[i,k]=(3i+k) mod 5 − 2，B[k,j]=(2k+j) mod 7 − 3，256 个结果逐一与三倍整数点积比较。每种精度均接受 14 条动态命令、48 个存储端口握手，经历 31 拍端口反压，并在 LDS 期间登记另一笔 DMA 完成。另检查 VFIL 拒绝、故障保持及重启。临时驱动只模拟 NI 完成事件。此处无综合、工艺延迟、吞吐或完整 Mesh 接入结论。
