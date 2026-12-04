"""Reuse constraint files written for one mesh on a bigger mesh that contains all its nodes
(e.g. the two-ring mesh inside the full box): match the nodes by position and add a
local2global dataset (old node id -> new node id) to a copy of each file.

usage: python3 -I remap_constraints.py <old.msh> <new.msh> <out dir> <constraint.h5> [...]
Both meshes must be gmsh 2.2 ASCII files.
Needs h5import on the PATH.
"""
import os, subprocess, sys

old_msh, new_msh, out_dir = sys.argv[1:4]
files = sys.argv[4:]


def nodes(path):
    lines = open(path).read().split("\n")
    i = lines.index("$Nodes")
    return [tuple(map(float, l.split()[1:4])) for l in lines[i + 2:i + 2 + int(lines[i + 1])]]


Xo, Xn = nodes(old_msh), nodes(new_msh)
key = lambda p: tuple(round(c, 12) for c in p)
index = {}
for i, p in enumerate(Xn):
    if key(p) in index:
        sys.exit(f"duplicate node position in {new_msh}: {p}")
    index[key(p)] = i
l2g = [index.get(key(p), -1) for p in Xo]
missing = sum(v < 0 for v in l2g)
if missing:
    sys.exit(f"{missing} of {len(Xo)} nodes of {old_msh} are not in {new_msh}")
dev = max(max(abs(a - b) for a, b in zip(Xo[i], Xn[j])) for i, j in enumerate(l2g))
print(f"{len(Xo)} nodes matched by position (max deviation {dev:.1e}); {len(Xn)} nodes in the new mesh")

os.makedirs(out_dir, exist_ok=True)
txt = os.path.join(out_dir, "local2global.txt")
cfg = os.path.join(out_dir, "local2global.cfg")
open(txt, "w").write("\n".join(map(str, l2g)) + "\n")
open(cfg, "w").write(f"PATH local2global\nINPUT-CLASS TEXTIN\nINPUT-SIZE 32\nRANK 1\nDIMENSION-SIZES {len(l2g)}\n"
                     "OUTPUT-CLASS IN\nOUTPUT-SIZE 32\nOUTPUT-ARCHITECTURE NATIVE\n")
for f in files:
    dst = os.path.join(out_dir, os.path.basename(f))
    if os.path.exists(dst):
        os.remove(dst)
    subprocess.run(["cp", f, dst], check=True)
    subprocess.run(["h5import", txt, "-c", cfg, "-o", dst], check=True)
    print("wrote", dst)
