# 自研 6×6 XY 单播 RTL

## 两种独立验证

[check.py](check.py) 读取算子回放的 adapter.csv、输入和 C-Model 末态。适用范围为 XOR8 布局、输入与输出不相交且每个输出块只写一次的算子。每源按 offer 顺序持续注入，512 B 事务拆为四拍，每拍 1024 位数据与 28 位测试标签。每拍独立路由，末端比较全部位、端点和拍序。覆盖无阻塞与注入反压两种模式。该回放用 C-Model 末态构造写数据，只检验传输，不能证明程序生成了正确的写数据。

[cluster.py](cluster.py) 生成可独立验算的置换。16 个 [控制器](../rtl/npu_cluster.sv) 同时运行各自的 65 字程序，按不同次序等待四个令牌。读请求、载荷和写响应各走一张 6×6 网络。窄平面使用 30 位包，宽平面为 1024 位载荷与 33 位头部，低 6 位目标编号，随后 6 位源编号、2 位 token、16 位 Shared 块号。宽平面再加两位拍号和一位写标志。每方向每拍允许一个包。宽口存储为行为模型，不包括 AXI 桥或宽度转换器。

[Router](npu_xy.sv) 采用每入口两拍队列、输出轮询和反压锁定。[NI](npu_ni.sv) 跟踪待发送、在途、地址与拍序，读应答或写响应校验成功后才能产生完成。[切片](npu_slice.sv) 按来源和 token 记录未完成写入及预期拍号，最后一拍需先有返回槽。相同 token 仅能在 WAIT 释放后再次使用。静默条件包含所有路由器输入 FIFO、NI、切片读写上下文、应答寄存器及控制器未释放的令牌。报告后继续观察 4 个边沿。

[负控](fault_tb.sv) 覆盖空闲写应答、未按序的读返回、写末拍先到、首拍重复、错误分片请求。校验失败置故障，拒绝错误拍。之前已接收的拍不回滚。故障在测试台直接判失败，未实现所有故障的系统级重试和恢复。当前实验只能验证有界测试中观察到的排空，不能推出所有流量组合的活性。

```sh
source npu/env.sh
s=$(mktemp -d)
python3 npu/fabric/check.py runs/qualification/kernels/square128/trial-10 "$s/df"
python3 npu/fabric/cluster.py "$s/cluster"
```

[联合计时模型](../sim/README.md) 保留 BookSim2 的事务接口、端点与打包时延。RTL 使用这里的直接分离通道。两者没有完成周期相关性校准。体系结构决策见[整芯片审视](../ARCHITECTURE.zh-CN.md)。

## 500 MHz 互联验收

`python -m npu.fabric.cluster "$s/cluster"` 在 16 核置换之前运行[单路由器检查](router_tb.sv)。在节点 7 对 30 位和 1,057 位各遍历 5 个输出、5 个轮询起点和 32 种请求集合。每种组合先通过一次实际传输设定起点，再同拍出入队。阻塞期间所有输入继续送入一拍，检查新请求不能抢占、两项队列满时关闭接收、放行后按轮询顺序排空。最后在满队列和锁定授权下复位。每种位宽要求 800 组通过，排空 6,000 拍数据，不含设定起点的传输。

[双节点分区](../experiments/fabric_pair.sv)将节点 7 的 DMA 桥与节点 6 的 Shared 切片直接接入三对相邻路由器。西侧为边界，另外五个邻接方向保留双向端口。使用与单路由器相同的时钟和负载。映射前自动运行[分区测试](../experiments/fabric_pair_tb.sv)，验证三个平面同时经过两个路由器并阻塞五拍，再通过真实端点从 Shared 块 0 读到本地块 3，写回 Shared 块 9。要求两次各 16 个 256 位本地子拍和 4 个 1,024 位 Shared 写拍数据、地址与完成令牌正确，停顿后完全排空。

```sh
source npu/env.sh
work=$(mktemp -d runs/fabric.XXXXXXXX)
python -m npu.experiments.core_ppa "$work/ppa" runs/elastic/OpenSTA/app/sta \
    --only router30 router1057 ni bridge slice fabric_pair
```

验收同时检查 `manifest.json` 的 `fabric_pair`、`failed_screens["500"]` 和 `timing.csv`。要求功能测试通过，失败清单为空，各分区 SS、TT、FF 建立与保持余量非负，TNS 为零，转换时间和电容均满足库限制，未约束输出只允许已核对的常量。联合分区与单元面积重叠，不能累加。该分区保留本地存储和 Shared 存储端口，不包含存储宏、全局取消信号树或全片布线。
