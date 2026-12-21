# D7 分布式 Shared 结果区实验

D7 的设计目标是让产生结果的核就近写回，并让其他核在发布后能按地址读取。对照方案为 [D6 集中写回](../gemm/README.md)。

## 代码入口

- [compile.py](compile.py) 使用静态 torch.export 前端，接受两个用户输入的单个 mm。D7 与 D6 位域相同，最高字节改为 0xD7。D7 结果位置与物理布局有独立契约。禁止向通用 v0.2 解码器提交。逻辑张量仍是 16×16 块、连续 A/B/C，无转置，无偏置，FP32 按 K 递增逐次舍入。
- [run.py](run.py) 选择最短合法分块，按读流量、指令字破同分。M、N 分别是 64r、64c 的整数倍，K 是 16 的整数倍。保留 D6 的分块准入限制。A 和 B 各至多 15 MiB，C 至多 2 MiB。加载器负责直接放置输入，通用 XOR8 的重排成本须单独算。
- [order.py](order.py) 生成 [order.svh](order.svh)。4×4、6×6 的活动槽数量均按每个操作数 6 块实现，按覆盖期限选择发射次序。2×2 先用 A 的第二行。硬件同沿覆盖、ACC 未就绪或重复写检查失败时立即报错。
- [lean.sv](lean.sv) 输入首地址固定为片内 0，与接受命令同拍发读请求，之后每拍各片 128 B，行为存储下一拍提供数据。A 左侧沿行向东，B 对右侧 0、1、2、3 行分别放置列 2、0、1、3 的流，向西后纵向分叉。最多 6 跳。预留模式中同距分叉复用寄存抽头。核内只选择本轮的两个块。无背压时 4×4 和 6×6 第 12 拍开始计算，拍号从 0 起算。
- [lean_pipe.sv](lean_pipe.sv) 16 级 K16，16×16 个位置每级各一次 FP32 FMA。反馈间隔为 16 或 36 个使能拍。36 拍时 20 行 FIFO 按奇偶分为两个深度 10、宽度 1 KiB 的单口逻辑 bank。每个宽 bank 可以物理分条，实际 SRAM/寄存器选择待确认。两套结果共用相同的 16 级计算峰值。
- [mapped.sv](mapped.sv) 在现有的两套 XY 平面上实现发布后远端只读。按 128 B 访问的 18 位物理地址，高 3 位选片，接着 4 位固定 1111，然后 1 位选分布式银行，8 位选行，2 位选 128 B 分段。C 的第 (i,j) 块对应核 (i mod 4,j mod 4)，行号 floor(i/4)×(N/64)+floor(j/4)。每片拥有同一行两核的结果段。启动新命令前，上一结果消费者须释放访问权，网络须排空。仅有一次在途 GEMM。无多租户一致性或自动重分布。
- [check.cpp](check.cpp) 只从输入镜像读数据，驱动 RTL 的同步 A/B 存储，独立检查覆盖、工作量和 bank 地址。通过 [remote.cpp](remote.cpp) 编译的版本给每一个 C 的 128 B 分段都发真实远端请求，源核 z 读取核 (z+5) mod 16，每七拍暂停接收一次。最终镜像在 Python 外层与合成输入对应的功能模型输出逐字节比较。主计时结束于最后一次 C 写入。远端读的周期单列。
- [edge.py](edge.py) 采用结果搬回边缘才算完成的计时方式。用每个实际 C 就绪时间和 A/B 占用创建静态链路日历，计算每个源何时可占用本地读口。源读入 RTL 重新回放，并与端口读回的实际字节核对。最后数据时刻来自链路模型。日历允许多播以外的静态转向，预留独占 6×6 的 128 B 数据链路，检查每拍的有向链路、源读写、目的片和完整覆盖。该回放采用独立的写通道模型。
- [cost.py](cost.py) 重算条件下限、核对两种布局的镜像并生成活动量。输入端翻转逐位核对 Verilator 计数，返回链路从黄金字节和实际退休顺序重建。统计仅涵盖有效数据，空闲保持，排除时钟、地址、请求包和门内部翻转。D7 发布前没有 C 跨核搬运。Python 3.10 及以上用于整数 bit_count。

## 从工程根目录执行

运行 `make distributed` 生成 24 组合成输入和 C-Model 期望值，构建 RTL 并检查写入、远端读取、非法命令、AOT 生成和随机停顿。输出位于 `runs/gemm-distributed/` 和 `reports/gemm-distributed/`。该流程可独立运行。若要比较 D6 与 D7 的数据翻转量，另需先执行 `make stream` 生成 D6 退休轨迹，并按下文准备局部综合结果。

单独验证 256³ 的完整计算和跨核回读可运行以下命令。结果只有在所有 1,024 个 128 B 读响应到齐、请求与数据网络排空后才生成。

```sh
d=runs/gemm-distributed/inputs/square256-fp16
out=runs/gemm-distributed
tmp=$(mktemp -d)
"$out/build-mapped/Vmapped" d714010001000100 "$d/input.bin" "$tmp/data.bin" "$tmp/trace.csv" 0
cmp "$tmp/data.bin" "$d/golden.bin"
```

## 局部综合

[ppa.py](ppa.py) 从原始 SystemVerilog 抽出精确 FMA 函数，对一条和四条级联路径进行 Yosys/ABC 映射。局部寄存器文件以 8 bit 数据通路比较。[paths.py](paths.py) 覆盖 D7 指令约束和一级计算选择。使用独立的 .local/tools/ppa-local 环境和 OpenROAD 测试库。局部综合是独立实验。没有项目工艺库的多角 STA，不能把这些纳秒数直接作为整芯片工作频率。

```sh
source npu/env.sh
p=.local/tools/ppa-local
mkdir -p "$p/ref"
uv venv --allow-existing --python 3.11 "$p/venv"
uv pip install --python "$p/venv/bin/python" 'yowasp-yosys==0.72.0.0.post1310'
url=https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD/master/test/Nangate45/Nangate45_typ.lib
printf '%s\n' "$url" > "$p/ref/ref.url"
curl -fLsS "$url" -o "$p/ref/ref.lib"
printf '%s  %s\n' 2efd0b32eb580e4e60e72fc0575bb3bc69aac907c91d908442e4ae6d7fe55895 "$p/ref/ref.lib" | shasum -a 256 -c -
python3 -m npu.experiments.gemm_cost.ppa
python3 -m npu.experiments.gemm_cost.paths
"$NPU_PYTHON" -m npu.experiments.gemm_cost.cost
```
