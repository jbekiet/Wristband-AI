"""Independent checks for this exact delivery. No ML libraries or inference."""
from csv import DictReader
from collections import Counter
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
from ingest import ROOT,OUT,MAIN,digest


def table(name):
    with (OUT/(name+".csv")).open(newline="") as f:
        return list(DictReader(f))


if __name__=="__main__":
    for line in (OUT/"sources.sha256").read_text().splitlines():
        expected,path=line.split("  ",1)
        assert digest(Path(path))==expected==digest(Path.home()/"Downloads"/Path(path).name)
    r=table("recordings")
    w=[v for v in r if v["device"]=="D2"]
    assert len(r)==6605 and len({i["key"] for i in r})==6605
    assert all(i["A_rows"]==i["G_rows"]=="4760" and not i["missing"] for i in r)
    assert Counter(i["label"] for i in w)=={"ADL":1992,"fall":523}
    assert {i["subject"] for i in r}=={f"S{n:02}" for n in range(1,16)}
    assert len({i["subject"] for i in w})==13
    assert len({i["subject"] for i in w if i["label"]=="fall"})==9
    assert len({i["activity"] for i in w})==79
    files=table("files")
    assert len(files)==26420 and not any(i["level"]=="error" for i in table("issues"))
    assert len({i["sha256"] for i in files if i["sensor"] in "AG"})==13210
    comp={i["key"]:i["component_1"] for i in table("wrist_components")}
    overlap=table("shared_segments")
    # Independently check every alleged match against original comma-separated bytes.
    with ZipFile(ROOT/"archives"/MAIN) as z:
        for e in overlap:
            k,l=e["first"],e["second"]
            i,j,n=map(int,[e["start_first"],e["start_second"],e["rows"]])
            assert k!=l and comp[k]==comp[l] and k[:3]==l[:3] and k[8]==l[8]
            for sensor in ("A","G"):
                a=z.read(f"FallAllD/{k}_{sensor}.dat").splitlines()[i:i+n]
                b=z.read(f"FallAllD/{l}_{sensor}.dat").splitlines()[j:j+n]
                assert a==b and len(a)==n
    print("Verified source hashes, recording keys, wrist inventory, and",len(overlap),"six-axis segment matches")
    with (OUT/"inventory.sha256").open("w") as f:
        for path in sorted([*OUT.glob("*.csv"),OUT/"sources.sha256",OUT/"extracted.sha256",
                            *Path("phase4").glob("*.py"),*OUT.glob("*.md")]):
            print(digest(path),path.as_posix(),sep="  ",file=f)

