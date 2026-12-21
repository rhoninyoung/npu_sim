# 单核 Core SPM 的三客户仲裁

[m16_local.sv](m16_local.sv) 实现 16 个独立单端口存储体。每个 bank 有 `BLOCKS` 行，每行 256 bit，按完整 32 B 读写。地址低 4 位为 bank，高 14 位为块号，每 16 拍构成一个 512 B 块。默认 64 块共 32 KiB，参数范围为 1 至 16384，最大配置为 8 MiB。各客户可访问任意 bank。[集成顶层](m16_tile.sv) 将端口 0、1、2 分别接到计算访存、网络读回写入和网络写出取数。

- 所有握手均在上升沿采样 `valid && ready`。客户端发出后必须保持 valid、读写方向、地址及写数据，直到握手。若握手后继续保持 valid，将解释为一笔新请求。
- 同一 bank 每拍只授权一次，指针从客户 0 开始，每次授权后指向获准客户的下一位。不同 bank 独立仲裁，单拍可启动三次物理访存。连续有效、合法的请求最多先让行两次。
- 写获准当拍 ready 为高，握手时更新存储。读获准的上升沿只采样存储，ready 仍为低。下一拍返回 ready 与数据，客户端在该拍上升沿采样。读回期间该客户从仲裁中排除，bank 可同时服务另一客户。若此时另一客户写入同一行，先前读返回写入前的数据。
- `conflict` 表示当前存在两个或三个尚待发往同一 bank 的合法请求。已发出的读返回不参与冲突统计。`fault` 在任一有效请求块号越界时拉高，该请求不会握手，也不会截断后写入其他行。合法客户可继续前进。复位同步清空轮转和待返回状态，不清除存储内容。初始化和故障处理由上层负责。

## 独立验证

从工程根目录运行。测试使用 5 个块，覆盖非二次幂深度。参考模型逐拍轮转选择客户，在读授权时取快照，并检查握手、256 位数据、冲突、错误、最长等待和最终全部 80 行内容。

```sh
source npu/env.sh
d=$(mktemp -d)
iverilog -g2012 -s local_tb -o "$d/local.vvp" npu/tile/m16_local.sv npu/tile/local_tb.sv
vvp "$d/local.vvp"
verilator --binary --timing -Wall -j 4 --Mdir "$d/obj" --top-module local_tb \
  npu/tile/m16_local.sv npu/tile/local_tb.sv
"$d/obj/Vlocal_tb"
```

Icarus 13 与 Verilator 5.054 对[同一测试](local_tb.sv)给出一致结果，其中一次故障为主动注入的越界访问。

```text
LOCAL_PASS cycles=3282 reads=2083 writes=2081 conflicts=1296 parallel=231 mixed=1578 faults=1
```

`parallel` 计三个客户同拍获得 bank 授权的周期，`mixed` 计读返回与其他物理请求同拍进行的周期。另对 1、5、64、16384 块配置完成 Icarus 展开与 Verilator 严格 lint。此处用 RTL 数组保存真实数据，采用单端口整拍授权，尚未接入 SRAM 宏、ECC、字节写掩码或半区仲裁。结果不包含物理时序与功耗验证。
