"""Create a source snapshot plus two self-contained, synthetic AOT replays."""
import argparse
from pathlib import Path
import hashlib
import json
from zipfile import ZipFile,ZIP_DEFLATED
from npu.review import verify
from npu.isa import ROOT,require,sha


def main(root,dest):
    checked=verify(root)
    names={}
    def include(path,name):
        require(path.is_file() and not path.is_symlink() and name not in names,"unexpected archive entry")
        names[name]=path.read_bytes()
    for f in ROOT.rglob("*"):
        if f.is_file() and f.suffix in (".cpp",".h",".hpp",".py",".sv",".svh",".s",".sh",".md",".json",".txt",".html"):
            include(f,"npu/"+str(f.relative_to(ROOT)))
    include(ROOT/"report/offline.py","run.py")
    for tag,loc in (("block","graphs/block-bf16/attention"),("tail","early-store/tail")):
        folder=root/loc
        prefix="demo/"+tag+"/"
        for sub in ("aot","inputs"):
            for f in (folder/sub).rglob("*"):
                if f.is_file():
                    include(f,prefix+str(f.relative_to(folder)))
        for f in [folder/"result/result.json",*(folder/"result").glob("output*.bin")]:
            include(f,prefix+"expected/"+f.name)
    include(root/"correlation/stream-tail-picked/predicted.csv","demo/tail/expected/predicted.csv")
    names["README.md"]="""# NPU 离线回放

在解压目录运行 `python3 -E -S -B run.py new_results`。需要 Python 3.9 或更高版本、CMake 3.18 或更高版本与支持 _Float16 的 C++17 编译器。使用小端 macOS 或 Linux，默认单配置构建。脚本检查文件摘要，在新目录构建功能模型，运行两个合成 BF16 程序并逐字节比较三个输出，再检查 K97 的所有逐周期模型发射记录。自检无需网络、PyTorch、模型权重下载、网络仿真器或 RTL 仿真器。

demo/block 是已编译的单头 Attention、残差、RMSNorm 和 SwiGLU 图。demo/tail 是提前写回的 128×97 乘 97×128 程序。常量和输入均来自本地合成数据。时序自检重放的是模型预测。要获得独立的 RTL 轨迹，请在完整项目中运行 make qualification。

npu 目录包含设计源码。重编译计算图需要 PyTorch。联合时序实验另需兼容的 meshsim 命令行工具。
""".encode()
    for f,digest in checked["source_sha256"].items():
        require(hashlib.sha256(names["npu/"+f]).hexdigest()==digest,"source changed")
    names["checksums.json"]=json.dumps({k:hashlib.sha256(v).hexdigest() for k,v in names.items()},
                                        indent=2,sort_keys=True).encode()
    with ZipFile(dest,"x",compression=ZIP_DEFLATED,compresslevel=6) as z:
        for k in sorted(names):
            z.writestr("NPU/"+k,names[k])
    print(len(names),dest,sha(dest))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence",type=Path)
    p.add_argument("new_zip",type=Path)
    args=p.parse_args()
    main(args.evidence,args.new_zip)
