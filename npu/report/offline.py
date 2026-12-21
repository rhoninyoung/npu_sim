"""Unpacked demo entrypoint. Only Python's standard library and a C++17 CMake build."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def require(condition,message):
    if not condition:
        raise ValueError(message)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path,help="fresh directory for the out-of-tree build and results")
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    output=args.output.resolve()
    for file,digest in json.loads((root/"checksums.json").read_bytes()).items():
        require(hashlib.sha256((root/file).read_bytes()).hexdigest()==digest,"file mismatch: "+file)
    output.mkdir(parents=True)
    build=output/"cmake"
    env=dict(os.environ,NPU_BUILD=str(build))
    def run(*args):
        subprocess.run(args,cwd=root,env=env,check=True)
    run("cmake","-S","npu","-B",build,"-DBUILD_TESTING=OFF","-DCMAKE_BUILD_TYPE=Release")
    run("cmake","--build",build,"--parallel","4")
    summary={}
    for tag,count in (("block",14),("tail",1)):
        case=root/"demo"/tag
        dest=output/tag
        run(sys.executable,"-E","-S","-B","-m","npu.execute",case/"aot",case/"inputs",dest)
        actual=json.loads((dest/"result.json").read_bytes())
        expected=json.loads((case/"expected/result.json").read_bytes())
        require(actual==expected and actual["launches"]==count,"result manifest mismatch")
        for out in actual["outputs"]:
            require((case/"expected"/out["file"]).read_bytes()==(dest/out["file"]).read_bytes(),"output differs")
        summary[tag]=dict(launches=count,matched_outputs=len(actual["outputs"]))
    manifest=json.loads((case/"aot/manifest.json").read_bytes())
    run(sys.executable,"-E","-S","-B","-m","npu.tile.cycles",case/"aot/k000/program",output/"prediction",
        "--blocks",str(manifest["placement"]["blocks"]))
    predicted=json.loads((output/"prediction/predicted.json").read_bytes())
    require(predicted["cycles"]==manifest["predicted_rtl_edges"],"cycle mismatch")
    require((output/"prediction/predicted.csv").read_bytes()==(case/"expected/predicted.csv").read_bytes(),
            "per-instruction edge mismatch")
    summary.update(status="PASS",predicted_edges=predicted["cycles"],checked_issues=predicted["issued"],
                   scope="synthetic BF16 functional replay and model only")
    (output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary)


if __name__=="__main__":
    main()
