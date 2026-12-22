"""Pinned ASAP7 7.5-track RVT NLDM libraries for the NPU synthesis probes."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

from ..isa import require, sha

TOOLS = Path(".local/tools/ppa-local")
YOSYS = TOOLS/"venv/bin/yowasp-yosys"
REPO = "https://github.com/The-OpenROAD-Project/asap7sc7p5t_28"
REV = "97f13d43256d3c43e76688d90e6d4f708669351c"
LIB_DIR = TOOLS/"asap7"/REV
PVT = {"TT": (0.70, 25), "SS": (0.63, 100), "FF": (0.77, 0)}
DRIVER = "INVx1_ASAP7_75t_R"
CONSTRAINTS = f"set_driving_cell {DRIVER}\nset_load 3.0\n"
# SHA-256 of the five binary file digests in family order, after extraction.
DIGEST = {
    "TT": "6ae80841a601968f2fe6137c7fb50312795991b13c03e7ab41a3e2b9f1f4bd67",
    "SS": "2333c1ece4b6a87643a2da8c86e56b9983cf489906155bff32ac9dfcf80e74e7",
    "FF": "c095ba78ff6e27048ce1e5d3d2cda036f69500edac6bf1208e31a5e16fc9c0ab",
}


def names(corner):
    # SIMPLE FF 211120 advertises 0.7 V / 25 C in its Liberty header.
    versions = dict(AO="211120", INVBUF="220122", OA="211120", SEQ="220123",
                    SIMPLE="250407" if corner=="FF" else "211120")
    return [f"asap7sc7p5t_{family}_RVT_{corner}_nldm_{date}.lib"
            for family,date in versions.items()]


def libraries(corner, directory=LIB_DIR):
    voltage,temp = PVT[corner]
    paths = [directory/name for name in names(corner)]
    for path in paths:
        require(path.is_file(), "Missing ASAP7 library. Run python -m npu.experiments.asap7")
        with path.open() as f:
            header = f.read(4096)
        for field in ('time_unit : "1ps";', 'capacitive_load_unit (1,ff);',
                      f"nom_voltage : {voltage};", f"nom_temperature : {temp};"):
            require(field in header, f"{path} expected {field}")
    data = b"".join(bytes.fromhex(sha(path)) for path in paths)
    require(hashlib.sha256(data).hexdigest()==DIGEST[corner], f"ASAP7 {corner} library drift")
    return paths


def mapping_flags():
    return " ".join(f"-liberty {path}" for path in libraries("TT"))


def provenance():
    return dict(process="ASAP7 predictive 7 nm", library="ASAP7sc7p5t RVT NLDM",
                source=f"{REPO}/tree/{REV}/LIB/NLDM", mapping="TT", time_unit="ps",
                corners={c:dict(voltage_V=v,temperature_C=t,sha256=DIGEST[c],files=names(c))
                         for c,(v,t) in PVT.items()})


def install(source=None):
    """Only the explicit setup command fetches library data."""
    if not LIB_DIR.exists():
        require(shutil.which("bsdtar"), "Install bsdtar for extracting the upstream 7z files")
        LIB_DIR.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=LIB_DIR.parent) as tmp:
            tree = source or Path(tmp)/"src"
            dest = Path(tmp)/"lib"
            dest.mkdir()
            files = [f"LIB/NLDM/{name}.7z" for c in PVT for name in names(c)]
            if source is None:
                subprocess.run(["git","init","-q",tree],check=True)
                def git(*args):
                    subprocess.run(["git","-C",tree,*args],check=True)
                git("remote","add","origin",REPO+".git")
                git("config","remote.origin.promisor","true")
                git("fetch","-q","--depth=1","--filter=blob:none","origin",REV)
                git("checkout","-q","FETCH_HEAD","--","LICENSE",*files)
            shutil.copyfile(tree/"LICENSE",dest/"LICENSE")
            for archive in files:
                with (dest/Path(archive).stem).open("wb") as f:
                    subprocess.run(["bsdtar","-xOf",tree/archive],stdout=f,check=True)
            for corner in PVT:
                libraries(corner,dest)
            dest.rename(LIB_DIR)
    for corner in PVT:
        print(corner,len(libraries(corner)),DIGEST[corner])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Use a local checkout instead of downloading")
    install(parser.parse_args().source)
