"""Build the offline bar counter update package from git tags.

    python update/build.py v0.2.2 [--out dist]

Writes dexi_vision-<tag>-update.tar.gz: install.sh, README.txt, SHA256SUMS and the three
bar counter files at <tag>. install.sh only replaces files that match a bar counter that
shipped (KNOWN below), so hand-edited drones are left alone.
"""
import argparse
import hashlib
import io
import os
import subprocess
import tarfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
# repo path -> path under install/dexi_vision on the drone (same order as FILES in install.sh)
FILES = [("src/bar_counter.py", "lib/dexi_vision/bar_counter.py"),
         ("src/bar_counter_node.py", "lib/dexi_vision/bar_counter_node.py"),
         ("config/bar_counter_params.yaml", "share/dexi_vision/config/bar_counter_params.yaml")]
# Every bar counter that shipped in a DEXI-OS image: v0.24 (v0.2.0), v0.24.1-rc1 (v0.2.1).
KNOWN = {"v0.2.0": "9ebd787", "v0.2.1": "v0.2.1"}


def show(ref, path):
    return subprocess.run(["git", "-C", REPO, "show", f"{ref}:{path}"], check=True,
                          capture_output=True).stdout


def sums(ref):
    return " ".join(hashlib.sha256(show(ref, src)).hexdigest() for src, _ in FILES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--out", default=os.path.join(REPO, "dist"))
    a = ap.parse_args()
    name = f"dexi_vision-{a.tag}-update"
    tarball = name + ".tar.gz"
    known = "\n".join(f'    [{v}]="{sums(ref)}"' for v, ref in {**KNOWN, a.tag: a.tag}.items())
    fill = lambda s: (s.replace("\r\n", "\n").replace("@VERSION@", a.tag).replace("@KNOWN@", known)
                      .replace("@TARBALL@", tarball).replace("@DIR@", name))

    entries = [("install.sh", fill(open(os.path.join(HERE, "install.sh")).read()).encode(), 0o755),
               ("README.txt", fill(open(os.path.join(HERE, "README.txt")).read()).encode(), 0o644)]
    lines = []
    for src, dst in FILES:
        data = show(a.tag, src)
        entries.append((f"files/{dst}", data, 0o755 if dst.endswith("_node.py") else 0o644))
        lines.append(f"{hashlib.sha256(data).hexdigest()}  {dst}")
    entries.append(("SHA256SUMS", ("\n".join(lines) + "\n").encode(), 0o644))

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, tarball)
    with tarfile.open(path, "w:gz") as t:
        for rel, data, mode in entries:
            ti = tarfile.TarInfo(f"{name}/{rel}")
            ti.size, ti.mode, ti.mtime = len(data), mode, int(time.time())
            ti.uname = ti.gname = "dexi"
            t.addfile(ti, io.BytesIO(data))
    print(path)


if __name__ == "__main__":
    main()
