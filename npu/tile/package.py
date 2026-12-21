"""Prepare a small self-contained lab artifact. All input data is synthetic."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from .check import RTL,HERE
from ..isa import sha,write_json,require
from ..fabric.cluster import physical


def prepare(root):
    out=root/"vcs-kit"
    out.mkdir()
    (out/"rtl").mkdir()
    shutil.copyfile(HERE/"vcs_runner.py",out/"run.py")
    src=RTL+[HERE/"array_tb.sv"]
    for f in src:
        shutil.copyfile(f,out/"rtl"/f.name)
    cases={}
    paths={"fp16":"array16/fp16","bf16":"array16/bf16",
           "aot-fp16":"array-aot/fp16/rtl","aot-bf16":"array-aot/bf16/rtl",
           "square128-serial":"array-rerank/trial-00","square128-grid":"array-rerank/grid",
           "square128-column":"array16/square128","square128-snake":"array-rerank/trial-11",
           "square128-window":"array-search/winner","square128-early":"early-store/square128/picked",
           "tail-base":"early-store/tail/previous","tail-early":"early-store/tail/picked"}
    for label,rel in paths.items():
        base=root/rel
        result=json.loads((base/"summary.json").read_bytes())
        require(result["status"]=="PASS" and result["cores"]==16,"array not validated")
        dest=out/label
        dest.mkdir()
        for f in ("sizes.hex","rom.hex","shared.hex"):
            shutil.copyfile(base/f,dest/f)
        shutil.copyfile(base/"issue.csv",dest/"reference.csv")
        expected=(base/"expected.bin").read_bytes()
        whole=expected+b"\xbc"*(262144-len(expected))
        (dest/"golden.hex").write_text("".join(whole[i:i+128][::-1].hex()+"\n"
                    for b in sorted(range(512),key=physical) for i in range(512*b,512*b+512,128)))
        keys="cycles issued req data ack lsu scatter gather overlap conflicts peak_issue".split()
        cases[label]=dict(evidence=rel,bf=int(result["dtype"]=="bf16"),blocks=len(expected)//512,metrics={k:result[k] for k in keys})
    (out/"README.md").write_text("""# NPU 并发 GEMM 功能包

在具备 VCS 的受控环境执行 `python3 run.py new_output`。需要 Python 3.9+ 标准库、可用的 VCS 和许可证。脚本检查输入摘要，编译本项目的 array_tb 和相关模块，执行 12 个案例，覆盖 2 个合成整数域、2 个非整数图、同一 128³ 数据的 6 种调度和 2 个 BF16 尾块调度。通过条件为全部 Shared 数据、逐条指令边沿与传输计数相符。比较基准来自 C-Model、独立数学参考和 Icarus 边沿记录。本机只做了 Icarus 日志回读，VCS 运行状态待实机验证。

全部测试输入在本地合成。范围为 16 核矩阵子系统。
""")
    files={str(f.relative_to(out)):sha(f) for f in out.rglob("*") if f.is_file()}
    write_json(out/"cases.json",dict(cases=cases,sources=["rtl/"+s.name for s in src],files=files))
    subprocess.run([sys.executable,out/"run.py",root/"kit-log-check","--check-existing",root],check=True)
    archive=shutil.make_archive(str(root/"npu-vcs-kit"),"zip",root,"vcs-kit")
    write_json(root/"kit.json",dict(status="PREPARED",simulator="VCS_NOT_RUN",file=Path(archive).name,
                                     sha256=sha(archive),cases=list(cases)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    prepare(parser.parse_args().root.resolve())
