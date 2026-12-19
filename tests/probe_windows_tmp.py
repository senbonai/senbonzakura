# Temporary probe: what the Windows runtime returns for links. Removed with the generator.
import os
import sys
from pathlib import Path

base = Path(sys.argv[1])
base.mkdir(parents=True, exist_ok=False)
(base / "real.bin").write_bytes(b"x")
os.symlink(base / "real.bin", base / "abs_link.bin")
os.symlink("real.bin", base / "rel_link.bin")
os.symlink(base / "gone.bin", base / "dangling_abs.bin")
os.symlink("gone.bin", base / "dangling_rel.bin")


def show(label, fn):
    try:
        print(f"  {label}", repr(fn()))
    except OSError as exc:
        print(f"  {label} RAISED", type(exc).__name__, exc.errno, exc.winerror if hasattr(exc, "winerror") else "")


for name in ["abs_link.bin", "rel_link.bin", "dangling_abs.bin", "dangling_rel.bin", "real.bin"]:
    path = str(base / name)
    print(name)
    show("islink", lambda: os.path.islink(path))
    show("readlink", lambda: os.readlink(path))
    show("realpath", lambda: os.path.realpath(path))
    show("lstat attrs", lambda: hex(os.lstat(path).st_file_attributes))
    show("isjunction", lambda: os.path.isjunction(path))
    target = os.readlink(path) if os.path.islink(path) else None
    if target is not None:
        joined = os.path.join(os.path.dirname(path), target)
        print("  joined", repr(joined))
        show("realpath(joined)", lambda: os.path.realpath(joined))
        show("lstat(joined) attrs", lambda: hex(os.lstat(joined).st_file_attributes))
        show("lstat(joined) islink", lambda: os.path.islink(joined))
