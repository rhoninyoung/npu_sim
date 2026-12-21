"""Render the self-contained operator comparison and compact tables from checked evidence."""
from pathlib import Path
import argparse
import json

def publish(out):
    payload=json.loads((out/"profile.json").read_bytes())
    template=Path(__file__).with_suffix(".html").read_text()
    data=json.dumps(payload,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")
    page=template.replace("/*DATA*/",data)
    with (out/"index.html").open("x") as f:
        f.write(page)
    lines=["# 各算子吞吐上限与周期明细","",
           "所有时间均为探索配置下的抽象周期。吞吐为每周期有效输出元素数，归约只计每行一个输出。"
           "上限和第一列达成率按逻辑工作量计算。第二列达成率使用当前程序实际指令和流量，第三列进一步固定分核、路径。"
           "百分比均用未舍入的数值计算。各分组内按逻辑达成率从低到高排。","","[计量方法](../../../docs/methodology.md) · [交互页](index.html) · [明细 CSV](profile.csv)",""]
    groups=[("wide","大尺寸 · 全部 16 核参与，输入 256×128，矩阵输出列数 128"),
            ("graph","3 个专用融合图 · 按原始形状"),
            ("suite","十组联合验证样例"),
            ("aligned","基础对齐 · 输入 32×48，矩阵输出列数 64"),
            ("tail","基础尾块 · 输入 37×49，矩阵输出列数 61")]
    for key,title in groups:
        lines.extend(["## "+title,""])
        if key!="suite":
            lines.extend(["FP16 与 BF16 分别验证，程序与周期相同。下表链接到 FP16 记录。",""])
        lines.extend(["| 算子 | 活跃核 | 理想周期 | 回放周期 | 上限吞吐 | 回放吞吐 | 逻辑达成 | 程序达成 | 分核达成 | DMA 放大 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for r in sorted(payload["rows"],key=lambda r:r["ideal_pct"]):
            if r["shape"]!=key or (key!="suite" and r["dtype"]!="fp16"):
                continue
            label=r["case"].removesuffix("-suite") if key=="suite" else r["name"]
            lines.append(f'| [{label}](../../../{r["evidence"]}/sim/summary.json) | {r["active"]} | {r["ideal_cycles"]:.2f} | {r["cycles"]} | '
                         f'{r["ideal_outputs_per_cycle"]:.3f} | {r["actual_outputs_per_cycle"]:.3f} | '
                         f'{r["ideal_pct"]:.2f}% | {r["chip_pct"]:.2f}% | {r["mapped_pct"]:.2f}% | {r["dma_amplification"]:.2f}× |')
        lines.append("")
    with (out/"tables.md").open("x") as f:
        f.write("\n".join(lines)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    publish(ap.parse_args().out)
