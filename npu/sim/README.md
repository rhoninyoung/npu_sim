# 指令与网络联合仿真

普通 DMA 的网络反馈需要外部 AXI 事务仿真器，配置方式见[验证指南](../../docs/verification.md)。从仓库根目录运行。输入目录包含 `c00.bin` 至 `c15.bin`，每条为 [V0.3 ISA](../spec/isa.json) 小端 64 位字。每次使用新输出目录。

`estimate`、`replay` 与 [tile.cycles](../tile/cycles.py) 遇到集体 ROM 时自动走[面板时序模型](../panel/timing.py)。它输出从取指到 EXIT 的周期和 panel.csv，每拍与实际 RTL 地址、发射、退休、写回及队列对照。该模式预留静态通道，不运行动态 XY 单播反馈。普通网络的 byte_hops 对此模式不适用。

```sh
source npu/env.sh
python3 npu/sim/tests.py "$NPU_MESHSIM"
python3 npu/sim/sweep.py runs/network-stride --pattern stride8 --cmodel build/npu-sim
python3 npu/sim/sweep.py runs/network-alias --pattern xor_collision --cmodel build/npu-sim
python3 npu/sim/replay.py runs/network-stride/program runs/network-single \
    --mesh-binary "$NPU_MESHSIM" --shared-blocks 640 \
    --compare-trace runs/network-stride/fp16/trace.csv
```

- `replay.py` 先运行 [所有权及初始化校验](../machine.py)，再将 16 个核的动态 DMA 交给本地 `meshsim axi`。传入的 `--shared-blocks` 限定本次启动的合法空间，默认 65536。可重复传入 `--compare-trace` 校验 C-Model 和控制 RTL 的发射身份。该校验不涉及周期对齐和算术。
- `npu.sim.replay.estimate(programs)` 接受已校验的 16 份整数指令列表，供编译搜索。首遍以单播无竞争代理估算，第二遍按载荷注入次序为端点与有向链路各保留一段连续服务，再重排核内指令。它省略控制包、细粒度信用和背压反馈，标记为 `ANALYTICAL_ESTIMATE`。候选入选后仍需外部网络仿真器回放。
- `sweep.py` 默认构造每核 4 次 K16 矩阵乘累加，再计算前 13 列 Softmax，零填充后 3 列。每次只改变一项设计，输出 `results.csv` 及各自原始证据。带 `--cmodel` 时，分别对 FP16、BF16 构造精确可表示的输入，独立计算每行期望值，比较整张 Shared 镜像及发射轨迹。用 `--program DIR` 可直接扫描已有程序，此时由调用方保证其数值正确性。

## 如何计时

[指令时序模型](replay.py) 定义逻辑 VLM 坐标、端口和就绪时间。[AXI 适配器](meshsim.py) 只在实际回放 DMA 时调用外部程序。几何参数与 [ISA](../spec/isa.json) 交叉检查。下表均采用抽象周期。

| 资源 | 默认规则 |
| --- | --- |
| 前端 | 每核一条顺序流，每周期至多发射一条。LOOP 头计一次，循环体重复总次数由 l 决定。执行跨指令重叠。先序列化 RAW、WAW、WAR，然后检查引擎、VLM、WAIT 和 EXIT 排空。每项只归入新增停顿 |
| VLM | 单活跃 warp。每 FP32 槽为 16 线程各 4 个 16 B 字，线程 t 的分区和分区内序号为 t 整除 4 和 t 模 4。warp 低两位选组，字索引选 bank，行号为 slot + 200×warp 高位。除 VMAT 和向量单元的双源读口外，每槽读写覆盖同组 64 个 bank，共用一条读写通路。每线程默认并行 4 字，`--vlm-words 1` 降至每槽 4 周期。异槽读取串行，同槽双源只取一次，写回和读取预约同一端口 |
| Core SPM | LSU 间隔为 512 除以 `--local-width`，默认 16 周期。LDS 另加启动 15 和 VLM 写回，STS、VST 另加启动 15 和转换 8。读取锁持有至传送结束。假设 DMA 与 LSU 各有服务口，缺少二者在本地 SRAM 的细粒度仲裁 |
| 执行 | VMAT 发射边沿同时快照两块 FP32 VLM，121 拍流水，独立发射间隔 1 拍。`MMA.Z` 可按序覆盖更早的矩阵写入。`MMA`、`STS`、`ACC2V` 最早在最新写入发射后第 121 拍取到结果。`EXIT` 等待所有在途结果。向量运算共享一个槽，16 行并行，时序取自[执行拍数](../vector/timing.py)。默认发射时快照两路源，VFIL 只锁存命令，写回后才恢复取指。ACC 搬移和访存转换单独按每拍 32 个元素估计 |
| 网络 | 中央 4×4 核各一个逻辑 NI，共 16 个计算端点。6×6 XY 单播，Shared 左右各 4 片，块号低三位与接下来三位异或选片，商为片内行号。核侧 DMA 每块 16×32 B，默认按完整块打包为 4×128 B，`--df-width 32` 对照。读返回以实际完成顺序串行拆包，写提前收集，两方向独立。假定每个在途块有完整缓冲 |
| DMA | 发射间隔与准备均为 32 周期。写打包另需 16 周期。Shared 固定响应服务参数为 50。读在最后拍完成次周期起拆包，结束后再等 8 周期才可 WAIT。写响应完成次周期起加 8。每核 4 个独立 token，必须逐一 WAIT。可用 `--pause` 暂停节点 7 的 master_R 接收至周期 512 |

`core.csv` 保留动态 seq、静态 pc、word、发射与完成时刻。`end` 表示结果可见或 DMA 可领取的首周期。每核的指令数加各项发射停顿恰为该核结束时刻，执行引擎服务可以重叠。全局 `cycles` 取最晚 EXIT 结束，`wait_cycles` 为所有核 WAIT 的停顿总和。`trace.csv` 单列出发射身份。`adapter.csv` 逐笔列出地址、打包、完成、拆包和可领取时刻。

[逐笔网络检查](meshsim.py)，核对事务身份、排空、有效字节、拍数及所有有向 DF 数据链路。按每笔实际时延更新核内排程，直到所有 offer 完全不变。`iterations.csv` 记录每轮变化。未收敛、超时或身份不一致均不发布 `summary.json`。无 DMA 程序跳过 Mesh，轮数为 0。结果含二进制、来源和程序哈希。指令与网络联合结果为 `HYBRID_ESTIMATE / UNMEASURED`。没有模拟 DDR、取指、CDC、多 warp、系统启动和 SRAM 真实宏时序，缺少整芯片 RTL 相关性，不能换算为量产延迟或能效。

## 一项会反转的设计判断

同一个合成程序在每种布局下固定 80 笔 DMA、40960 B，FP16 和 BF16 均通过整镜像检查。示例来自上述命令及 `--pattern linear`。表中为更新向量执行时序后的联合回放周期。SFU 32 通道为分析假设，RTL 为 16 通道。

| 地址构造 | 默认 XOR8 | 低三位 stripe8 | 12 挂点 | XOR8 且 DF 每拍 32 B | XOR8 且 SFU 32 通道 |
| --- | ---: | ---: | ---: | ---: | ---: |
| linear | 2008 | 2008 | 2002 | 2034 | 1536 |
| stride8 | 2008 | 2095 | 2018 | 2060 | 1536 |
| xor_collision | 2095 | 2008 | 2002 | 2843 | 1623 |

stride8 让每核首块号为 8 倍核号，低三位选片造成热点。xor_collision 让每个块的两组三位相等，异或后全部进入第 0 片。两者性能排序反转。应由分配器显式考察地址颜色，联合回放检验候选。冲突样例中 DF 每拍 32 B 的快速代理给出 3047 周期，比联合回放高 204 周期。单个合成样例不能决定 Shared 容量、SFU 面积或网络宽度。
