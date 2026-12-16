"""Verify a public checkout or the proposed Git inventory without staging files."""
import argparse
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "PUBLICATION.sha256"
TESTS = ["phase7_1.tests.Reliability.test_" + name for name in
         ("impossible", "saturation", "invalid", "guard", "temporal", "hold")]


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--git", action="store_true", help="compare to tracked and eligible files")
    parser.add_argument("--tests", action="store_true", help="run synthetic tests in a clean directory")
    args = parser.parse_args()
    paths = set()
    for line in (ROOT / MANIFEST).read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = ROOT / name
        require(path.resolve().is_relative_to(ROOT) and path.is_file() and not path.is_symlink(),
                f"Missing or unsafe path {name}")
        require(name not in paths and name != MANIFEST, f"Duplicate or recursive entry {name}")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"Hash mismatch {name}")
        paths.add(name)
    require(paths, "Empty manifest")
    if args.git:
        files = subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT)
        inventory = set(files.decode("utf-8").split("\0")) - {""}
        require(inventory == paths | {MANIFEST}, "Git inventory differs from manifest")
    count = 0
    for name in sorted(paths):
        if not name.endswith(".md"):
            continue
        doc = ROOT / name
        for link in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
            ref = urlsplit(link)
            if ref.scheme in ("http", "https"):
                continue
            target = (doc.parent / unquote(ref.path)).resolve() if ref.path else doc
            require(target.is_relative_to(ROOT) and
                    target.relative_to(ROOT).as_posix() in paths | {MANIFEST},
                    f"Unpublished link in {name} {link}")
            count += 1
    print(f"Verified {len(paths)} file hashes and {count} local Markdown links.", flush=True)
    if args.tests:
        with tempfile.TemporaryDirectory() as tmp:
            for name in paths:
                if name.endswith(".py"):
                    dest = Path(tmp) / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(ROOT / name, dest)
            # Isolate imports from PYTHONPATH, user site and the original project.
            command = "import sys, unittest; sys.path.insert(0, '.'); unittest.main(module=None)"
            subprocess.run([sys.executable, "-I", "-B", "-c", command, "-v", *TESTS],
                           cwd=tmp, check=True)


if __name__ == "__main__":
    main()
