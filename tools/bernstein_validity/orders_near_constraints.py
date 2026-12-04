"""Per-element order file for polyfem: cubic (P3) elements around the nodes a set of
constraint files touch, linear (P1) elsewhere.

usage: python3 -I orders_near_constraints.py <mesh.msh> <orders.txt> <constraint.h5> [<constraint.h5> ...]
       [--set touching|minimal] [--high 3] [--low 1]

  touching  every element with a vertex on a constrained node, plus the minimal set (default)
  minimal   only what polyfem needs to keep every constrained node: all the elements around
            each edge or face that carries a constrained high-order node (polyfem gives a
            shared edge or face the lowest order among its elements)

Use the output with
    "space": {"discr_order": "<orders.txt>", "basis_type": "Bernstein",
              "advanced": {"mixed_order_input_nodes": true}}
and keep the P3 msh as the geometry. The mesh must be a gmsh 2.2 or 4.1 ASCII file of 20-node
(P3) tetrahedra or 10-node (P3) triangles; the constraint files are polyfem constraint
resources with A_triplets (columns are input-mesh nodes, mapped through local2global if the
file has one) and b. Hard constraints with a projection (A_proj) are fine: polyfem leaves the
projection out when some input nodes are not FE nodes. Needs h5dump on the PATH.
"""
import argparse, collections, math, subprocess, sys

ap = argparse.ArgumentParser()
ap.add_argument("mesh"); ap.add_argument("out"); ap.add_argument("constraints", nargs="+")
ap.add_argument("--set", choices=["touching", "minimal"], default="touching")
ap.add_argument("--high", type=int, default=3); ap.add_argument("--low", type=int, default=1)
a = ap.parse_args()

# gmsh P3 layouts: vertices, 2 nodes per edge (from the edge's first vertex), then one node per
# face (tetrahedron, type 29) or one interior node (triangle, type 21)
LAYOUT = {
    "29": dict(dim=3, nv=4, edges=[(0, 1), (1, 2), (2, 0), (3, 0), (3, 2), (3, 1)],
               faces=[(0, 2, 1), (0, 1, 3), (0, 3, 2), (3, 1, 2)]),
    "21": dict(dim=2, nv=3, edges=[(0, 1), (1, 2), (2, 0)], faces=[(0, 1, 2)]),
}


def h5(path, dataset):
    """Values of an HDF5 dataset as strings, via h5dump (no h5py needed)."""
    out = subprocess.run(["h5dump", "-d", dataset, "-y", "-w", "0", "--noindex", path],
                         capture_output=True, text=True, check=True).stdout
    body = out[out.index("DATA {") + len("DATA {"):]
    body = body[:body.index("}")]
    return body.replace(",", " ").split()


def h5_dims(path, dataset):
    out = subprocess.run(["h5dump", "-H", "-d", dataset, path], capture_output=True, text=True, check=True).stdout
    return [int(d) for d in out.split("DATASPACE")[1].split("(")[1].split(")")[0].split(",")]


def read_msh(path):
    """Nodes (in file order, which is polyfem's input node order) and elements (type, node
    indices) of a gmsh 2.2 or 4.1 ASCII file."""
    lines = open(path).read().split("\n")
    version = lines[lines.index("$MeshFormat") + 1].split()[0]
    i = lines.index("$Nodes")
    if version.startswith("2"):
        rows = [l.split() for l in lines[i + 2:i + 2 + int(lines[i + 1])]]
        tags = [int(r[0]) for r in rows]
        X = [tuple(map(float, r[1:4])) for r in rows]
        i = lines.index("$Elements")
        els = [(r[1], [int(v) for v in r[3 + int(r[2]):]]) for r in (l.split() for l in lines[i + 2:i + 2 + int(lines[i + 1])])]
    elif version.startswith("4"):
        n_blocks, k = int(lines[i + 1].split()[0]), i + 2
        tags, X = [], []
        for _ in range(n_blocks):
            n = int(lines[k].split()[3])
            tags += [int(l) for l in lines[k + 1:k + 1 + n]]
            X += [tuple(map(float, l.split()[:3])) for l in lines[k + 1 + n:k + 1 + 2 * n]]
            k += 1 + 2 * n
        i = lines.index("$Elements")
        n_blocks, k, els = int(lines[i + 1].split()[0]), i + 2, []
        for _ in range(n_blocks):
            _, _, etype, n = lines[k].split()
            els += [(etype, [int(v) for v in l.split()[1:]]) for l in lines[k + 1:k + 1 + int(n)]]
            k += 1 + int(n)
    else:
        sys.exit(f"unsupported msh version {version}")
    index = {t: j for j, t in enumerate(tags)}
    return X, [(etype, [index[v] for v in nodes]) for etype, nodes in els]


X, elements = read_msh(a.mesh)
# skip points and lines (boundary markers some files carry)
elements = [(etype, nodes) for etype, nodes in elements if etype not in ("15", "1", "8", "26")]
T, types = [], set()
for etype, nodes in elements:
    if etype not in LAYOUT:
        sys.exit(f"element type {etype} is neither a 20-node tetrahedron (29) nor a 10-node triangle (21)")
    types.add(etype)
    T.append(nodes)
if len(types) != 1:
    sys.exit(f"mixed element types {sorted(types)}")
L = LAYOUT[types.pop()]
DIM, NV, EDGES, FACES = L["dim"], L["nv"], L["edges"], L["faces"]
FIRST_FACE_NODE = NV + 2 * len(EDGES)
m = len(T)

# the edge or face (as a set of vertices) each high-order node lies on, from the gmsh layout;
# where an element is straight, check the node sits where that layout puts it
support, n_checked, n_off = {}, 0, 0
for t in T:
    v = [X[k] for k in t[:NV]]
    h = sum(math.dist(v[x], v[y]) for x, y in EDGES) / len(EDGES)
    for k, (x, y) in enumerate(EDGES):
        for s, w in ((NV + 2 * k, 1 / 3), (NV + 1 + 2 * k, 2 / 3)):
            support[t[s]] = frozenset((t[x], t[y]))
            want = [v[x][d] + w * (v[y][d] - v[x][d]) for d in range(3)]
            n_checked += 1
            n_off += math.dist(X[t[s]], want) > 1e-6 * h
    for k, f in enumerate(FACES):
        support[t[FIRST_FACE_NODE + k]] = frozenset(t[j] for j in f)
        want = [sum(v[j][d] for j in f) / 3 for d in range(3)]
        n_checked += 1
        n_off += math.dist(X[t[FIRST_FACE_NODE + k]], want) > 1e-6 * h
print(f"{m} elements, {len(X)} nodes; {n_off} of {n_checked} high-order nodes are off the straight-element layout"
      + (" (curved elements: fine, but a P1 element there becomes straight)" if n_off else ""))

# constrained input nodes: nonzero columns of every constraint matrix
C = set()
for path in a.constraints:
    cols = [int(c) for c in h5(path, "/A_triplets/cols")]
    vals = [float(c) for c in h5(path, "/A_triplets/values")]
    per_node = h5_dims(path, "/b")[-1] == DIM
    nodes = {c if per_node else c // DIM for c, val in zip(cols, vals) if val != 0}
    # a resource written for another mesh maps its node ids through local2global
    if subprocess.run(["h5ls", path + "/local2global"], capture_output=True).returncode == 0:
        l2g = [int(v) for v in h5(path, "/local2global")]
        nodes = {l2g[v] for v in nodes}
    print(f"{path}: {len(nodes)} constrained input nodes")
    C |= nodes

edge_els, face_els = collections.defaultdict(list), collections.defaultdict(list)
for e, t in enumerate(T):
    for x, y in EDGES:
        edge_els[frozenset((t[x], t[y]))].append(e)
    for f in FACES:
        face_els[frozenset(t[j] for j in f)].append(e)
around = lambda s: (edge_els if len(s) == 2 else face_els)[s]

high = {e for v in C if v in support for e in around(support[v])}
n_minimal = len(high)
if a.set == "touching":
    high |= {e for e, t in enumerate(T) if any(v in C for v in t[:NV])}

lost = sum(1 for v in C if v in support and not all(e in high for e in around(support[v])))
if lost:
    sys.exit(f"{lost} constrained nodes would not be FE nodes")

ne = sum(1 for els in edge_els.values() if all(e in high for e in els))
nf = sum(1 for els in face_els.values() if all(e in high for e in els))
fe_nodes = len({v for t in T for v in t[:NV]}) + 2 * ne + nf
open(a.out, "w").write("".join(f"{a.high if e in high else a.low}\n" for e in range(m)))
print(f"{a.set}: {len(high)} of {m} elements P{a.high} (minimal set: {n_minimal}), the rest P{a.low}; "
      f"{fe_nodes} FE nodes ({DIM * fe_nodes} dofs) instead of {len(X)}; written to {a.out}")
