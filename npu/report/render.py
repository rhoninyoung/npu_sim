"""Publish a self-contained, offline architecture review from fully checked runs."""
from pathlib import Path
import argparse
import json
from npu.review import verify,read
from npu.isa import require,write_json

HERE=Path(__file__).parent


def publish(root,dest):
    data=verify(root)
    data["sensitivity"]=read(root/"reprice/summary.json")["rows"]
    for row in data["kernels"]:
        trial=root/"kernels"/row["name"]/f'trial-{row["winner"]:02}'
        x=read(trial/"sim/summary.json")
        row.update(ends=x["core_ends"],critical=x["critical_core"],rounds=x["rounds"],
                   stalls=x["per_core"][x["critical_core"]]["stalls"],
                   instructions=x["per_core"][x["critical_core"]]["instructions"])
        require(row["instructions"]+sum(row["stalls"].values())==row["best"],"front-end accounting")
    hw=data["array"]
    data["schedules"]=[dict(key=r["name"],model=r["model"],rtl=r["rtl"],traffic=r["traffic"])
                       for r in hw["rerank"]["runs"]]
    data["schedules"].append(dict(key="second",model=hw["search"]["booksim"],
                                   rtl=hw["search"]["rtl"],traffic=hw["search"]["selected"]["data"]*128))
    square128=hw["early"]["cases"]["square128"]
    data["schedules"].append(dict(key="third",model=square128["picked"]["booksim"],rtl=square128["picked"]["rtl"],
                                  traffic=square128["selected"]["data"]*128))
    timing={r["case"]:r for r in hw["correlation"]["rows"]}
    cases={"trial-10":"array16/square128","second":"array-search/winner","third":"early-store/square128/picked"}
    for row in data["schedules"]:
        case=cases.get(row["key"],"array-rerank/"+row["key"])
        require(row["rtl"]==timing[case]["cycles"],"chart edge mismatch")
        row["critical"]=timing[case]["critical"]
    tail=hw["early"]["cases"]["tail"]
    data["validation"]=dict(issued=hw["correlation"]["compared_issues"],runs=len(timing),
                            before=tail["previous"]["rtl"],after=tail["picked"]["rtl"])
    dest.mkdir(parents=True,exist_ok=True)
    report=dest/"review.html"
    metrics=dest/"results.json"
    require(not report.exists() and not metrics.exists(),"use a new report destination")
    write_json(metrics,data)
    digest=json.dumps({key:data[key] for key in ("kernels","graphs","sensitivity","regression","graph_launches","schedules","validation")},
                      ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")
    report.write_text((HERE/"template.html").read_text().replace("/*DATA*/",digest))
    print(report,metrics)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("evidence",type=Path)
    ap.add_argument("new_report",type=Path)
    args=ap.parse_args()
    publish(args.evidence,args.new_report)
