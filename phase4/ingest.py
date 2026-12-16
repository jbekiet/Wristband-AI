"""Copy and verify original FallAllD files. Never overwrite a differing file."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile
from hashlib import sha256, file_digest
from shutil import copyfileobj
import re

ROOT = Path("data/raw/FallAllD")
OUT = Path("results_v4/inventory")
MAIN = "FallAllD__zip.zip"
SCRIPTS = "scripts.zip"
PDF = "simulated falls and ADLs- list.pdf"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def put(job):
    target,raw = job
    expected = sha256(raw).hexdigest()
    if not target.exists():
        with target.open("xb") as f:
            f.write(raw)
    if digest(target)!=expected:
        raise ValueError(f"Different extracted contents: {target}")
    return f"{expected}  {target.as_posix()}\n"


def members(z, folder, prefix):
    seen = set()
    target = ROOT/folder/prefix
    target.mkdir(exist_ok=True)
    for i in z.infolist():
        if (not re.fullmatch(prefix+r"/[A-Za-z0-9_.-]+\.(dat|m|txt|py)",i.filename)
                or i.filename.lower() in seen or i.file_size>2000000 or i.flag_bits & 1):
            raise ValueError(i.filename)
        seen.add(i.filename.lower())
        yield target/Path(i.filename).name,z.read(i)  # checks ZIP CRC to EOF


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    for sub in ("archives","recordings","documentation","official_scripts","videos"):
        (ROOT/sub).mkdir(parents=True,exist_ok=True)
    lines = []
    for name in (PDF,SCRIPTS,MAIN):
        src = Path.home()/"Downloads"/name
        dst = ROOT/("documentation" if name==PDF else "archives")/name
        expected = digest(src)
        if not dst.exists():
            with src.open("rb") as a, dst.open("xb") as b:
                copyfileobj(a,b,1024**2)
        if digest(dst)!=expected:
            raise ValueError(f"Mismatch {name}")
        lines.append(f"{expected}  {dst.as_posix()}\n")
    (OUT/"sources.sha256").write_text("".join(lines),encoding="utf8")
    with ThreadPoolExecutor(10) as pool, (OUT/"extracted.sha256").open("w") as out:
        for name,folder,prefix in [(SCRIPTS,"official_scripts","scripts"),(MAIN,"recordings","FallAllD")]:
            with ZipFile(ROOT/"archives"/name) as z:
                for i,line in enumerate(pool.map(put,members(z,folder,prefix),buffersize=64),1):
                    out.write(line)
                    if i%5000==0: print(i,flush=True)
                print(name,i,flush=True)
