# Mixed-order Bernstein (P3 near the constraints, P1 elsewhere): handoff notes

What was done, how to switch it on, what it gives, how it works and what is still open.
Written so another person, or another Claude session, can pick it up. It builds on option 2
(`BERNSTEIN_VALIDITY_HANDOFF.md`): every run below has `solver/advanced/bernstein_validity`
on.

## TL;DR

- **What it is.** The input is a straight P3 mesh with constraints (soft and hard) given on
  its nodes. Only the elements near the constrained nodes need to curve, so they stay P3 and
  every other element becomes P1. polyfem already supports per-element orders
  (`space/discr_order` from a file); this work makes the input-node constraints, the
  Bernstein validity form (option 2) and the solution output work with them.
- **One switch.** `space/advanced/mixed_order_input_nodes` (default `false`). Off, polyfem
  behaves as on PR #575: mixed orders get no input-node mapping and the validity form
  rejects them, with an error that names the switch. Uniform orders are unaffected either
  way: same energies, to every printed digit.
- **Order file.** `tools/bernstein_validity/orders_near_constraints.py` writes it from the
  mesh and the constraint files. Two sets:
  - `touching` (the default): every element with a vertex on a constrained node, plus the
    minimal set;
  - `minimal`: only what keeps every constrained node an FE node.
- **3D results: use `touching`.**
  - indorelax full box: 2.2× faster (5:36 vs 12:29 min), 3.7 vs 13.8 GB, 75% fewer DOFs,
    same energy within 0.0005%.
  - indorelax two-ring mesh: 1.5× faster, 3.0 vs 6.6 GB, 60% fewer DOFs, same energy.
  - `minimal` converges far more slowly: 160 iterations on the two-ring mesh, and on the
    full box it had not converged after 216.
- **2D (22 C1-fitting cases): use `touching`.** It saves a median 24% of the DOFs at a
  median +0.14% energy. 18 of the 22 cases are within 1%. 241943 (+10%) and 210843 (+6%)
  are the exceptions. All 88 runs pass the final MiSo check, and the hard constraints are
  met exactly as in uniform P3.

## Using it

```sh
python3 -I tools/bernstein_validity/orders_near_constraints.py mesh_cubic.msh orders_touching.txt \
    mesh_cubic_system.h5 mesh_cubic_laplacian_system.h5 [--set touching|minimal]
```

```json
"space": {
  "discr_order": "orders_touching.txt",
  "basis_type": "Bernstein",
  "advanced": {"mixed_order_input_nodes": true}
},
"output": {"data": {"solution": "solution.txt", "advanced": {"reorder_nodes": true}}}
```

- Keep the P3 msh as the geometry.
- The script needs `h5dump`. It reads gmsh 2.2 and 4.1 ASCII files of P3 tets (type 29)
  or P3 triangles (type 21), and follows a constraint file's `local2global`.
- The script refuses an order set that would drop a constrained node. polyfem refuses one
  too (see below).
- `tools/bernstein_validity/configs/mixed_order.json` is the 3D indorelax setup. Put the
  mesh, the two constraint files and the order file next to it, then run
  `PolyFEM_bin -j mixed_order.json`.
- With Bernstein bases the orders must be 1 and one higher order (an error says so
  otherwise; see "Why only orders 1 and 3").

## How it works

### Elimination of the high-order nodes (polyfem's existing mixed-order space)

1. Every edge and face gets the **lowest order among the elements that share it**: all the
   tets around an edge, and the two tets of a face (`compute_edge_face_orders`; for
   conforming meshes, `tet_local_to_global` marks the lower-order edges and faces with -10
   / -1 node ids).
2. FE nodes are created only where that order calls for them:
   - every vertex;
   - 2 nodes on each order-3 edge;
   - 1 node on each order-3 face (a P3 tet has no interior node; a P3 triangle has one).

   Order-1 edges and faces get none. **This is the first elimination:** inside the P1
   region the high-order input nodes never become unknowns.
3. A P3 element next to a P1 element keeps its 20 local basis functions. Those on the shared
   edge or face have no node of their own: polyfem evaluates the P1 neighbour's basis at the
   local node's lattice position and attaches those weights to the neighbour's vertex DOFs
   (the interface loop of `LagrangeBasis3d::build_bases`, `global().emplace_back(...,
   w * other_global.val)`). An edge node at 1/3 gets the coefficient (2/3)·a + (1/3)·b; a
   face node gets (a + b + c)/3. **This is the second elimination:** the interface
   coefficients are fixed combinations of the vertex DOFs, built into the basis. There are
   no multipliers and no extra equations; the system just has fewer unknowns.

#### Why only orders 1 and 3

This is exact for Bernstein bases because a linear function's cubic Bernstein coefficients
are its values at the lattice points (linear precision). The P3 element therefore matches its
P1 neighbour exactly on the shared edge or face, and the displacement stays continuous. It is
not exact for P2 next to P3, because Bernstein coefficients are not point values. A
shared P3/P1 edge or face stays straight; the P3 element's other edges and faces can curve.

### What this branch adds

1. **Input-node mapping** (`VarForm::build_node_mapping`)
   - The input node → FE node map is built for mixed orders too, from the existing
     MeshNodes bookkeeping. An input node with no FE node maps to -1.
   - Behind the switch. With Bernstein bases, it also checks that the orders are 1 and one
     higher order.
2. **Constraints** (`SolveData.cpp`: `constraint_local2global`, `check_constraint_columns`,
   `check_constraint_positions`)
   - Constraint columns are input nodes. They are mapped through the file's own
     `local2global` (if any) and then to FE nodes.
   - A nonzero entry on a node that maps to -1 is an error that says which elements need
     the higher order. Before, it was an out-of-range write.
   - If the file has `x0`, the mapped nodes' positions are checked against it.
   - A hard constraint's precomputed projection (`A_proj`, `b_proj`: a null-space basis over
     every input node) is left out when some of its nodes are not FE nodes. The solver then
     computes the null space from A by QR. A control run (uniform P3 without the
     projection) gives identical results on all 22 2D cases.
   - These checks change nothing when every input node is an FE node.
3. **Validity form** (`BernsteinValidityForm::elevate_lower_order_elements`, behind
   `Params::mixed_orders`, which the switch sets)
   - The certificate, the Jensen bound and the derivatives assume one local basis. Each
     lower-order element is therefore rewritten in the highest order's basis:
     1. evaluate the 20 cubic functions (V) and the element's own functions (Φ) at the
        cubic lattice;
     2. solve V·C = Φ, checked to 1e-9;
     3. build 20 cubic functions whose global weights are those combinations of the
        element's DOFs.
   - Everything downstream runs unchanged, and the chain rule is in the weights. The final
     static check uses the real bases.
   - The self-test (`POLYFEM_BERNSTEIN_SELFTEST=1`) also samples two elevated elements.
4. **Output** (`ElasticVarForm::save_solution_matrix`, with `reorder_nodes`)
   - One row per input node, as with uniform P3. FE nodes get their DOF value (a Bernstein
     coefficient).
   - Every other input node gets the evaluated FE solution at its reference position. For a
     P1 element that is the degree-elevated coefficient (linear precision), so input node +
     row is a P3 control point.
   - Without the switch the mapping is empty, and the old path writes the solution
     unordered.

### Verified

- **Uniform regression:** uniform P3 gives the same energies with the switch on, off or
  unset (2D, to every printed digit).
- **Mixed orders reproduce the benchmark:** the touching and minimal runs with the switch
  give the same energies as the benchmark runs (all 22 2D cases, to every printed digit).
- **Errors name the switch or the bad element:**
  - mixed orders without the switch: `... mixed element orders need
    space/advanced/mixed_order_input_nodes`;
  - a Bernstein order file with a P2 element: `element orders must be 1 or 3`.
- **Node mapping:** every mapped input node sits exactly at its FE node (max |x0 − node|
  = 0), and every constrained DOF is kept.
- **Elevated elements:** the self-test's gradient and Hessian match finite differences to
  5e-9 relative, and polysolve's directional FD check of the full gradient agrees to 1e-9.
- **Hard constraints in 2D:** ‖Au − b‖ is the same for uniform, touching and minimal.

## Benchmarks

All runs below use option 2 with `Eigen::AccelerateLLT`, 4 threads per run and two runs at
a time. The configs differ only in `discr_order`.

### 3D

Full box: `indorelax_full_box_cubic`. It reuses the indorelax constraints through
`remap_constraints.py`: all 66,749 two-ring nodes appear in the box mesh at identical
positions. Its Dirichlet boundary is the box.

| Model | Variant | P3 tets | DOFs | Iterations | Solve | s/iter (linear solve / assembly / validity Hessian) | Peak RSS | Energy vs uniform |
|---|---|---|---|---|---|---|---|---|
| full box (23,812 tets) | uniform | 23,812 | 343,599 | 49 | 12:29 min | 9.89 / 3.03 / 2.65 | 13.8 GB | – |
| | touching | 6,446 | 85,812 | 49 | 5:36 min | 0.59 / 3.49 / 3.40 | 3.7 GB | <0.0005% |
| | minimal | 3,870 | 46,341 | 216+ (stopped at 18:54 min, not converged) | – | – | 2.5 GB | +0.018% at stop |
| two-ring (13,431 tets) | uniform | 13,431 | 200,247 | 50 | 4:07 min | 1.98 / 1.65 / 1.45 | 6.6 GB | – |
| | touching | 6,446 | 80,061 | 50 | 2:40 min | 0.34 / 1.55 / 1.47 | 3.0 GB | <0.0005% |
| | minimal | 3,870 | 40,590 | 160 | 8:04 min | 0.11 / 1.53 / 1.49 | 1.8 GB | +0.027% |

- **The saving is the linear solve.** Assembly and the validity-form Hessian do not
  shrink, because the form handles every P1 element as a 20-function cubic.
- **Half the iterations are polishing.** Uniform and touching both come within 0.01% of the
  final energy at about iteration 26 of 49–50. The rest only brings the gradient down to the
  tolerance.
- **Minimal never settles.** On the full box its gradient stayed around 1e7, against about
  1e3 at convergence for the others.

### 2D (22 cases, 10-node triangles, C1 soft and hard constraints)

These use the same settings as the option 2 runs in `BERNSTEIN_VALIDITY_HANDOFF.md`:
Discrete check, Newton, gradient tolerance 1e-4, 1 thread. To rerun them:

```sh
python3 -I tools/bernstein_validity/run_cases.py <cases> <out> option2,option2_touching,option2_minimal --jobs 4
```

| | DOFs saved (median) | Energy vs uniform (median / max) | Cases within 1% |
|---|---|---|---|
| touching | 24% | +0.14% / +10.0% | 18 of 22 |
| minimal | 61% | +6.3% / +61% | 2 of 22 |

- Touching cases above 1%: 241943_tracking_c1off (+10.0%), 241943_tracking_c1on (+9.6%),
  210843_tracking_c1on (+6.7%) and 210843_tracking_c1off (+5.6%).
- 241943 has only 29 elements, so there are few P1 elements to spare.
- Solve times are under a second, so time is not a criterion in 2D.

An HTML report with these tables, convergence charts and interactive renderings (input and
result, P3 elements in orange and P1 in gray, 3D cut and surface views, all 2D cases) was
shared separately. It is too large for the repository.

## Tools (`tools/bernstein_validity/`)

| Script | Usage |
|---|---|
| `orders_near_constraints.py` | Order file from a P3 msh and its constraint files: `python3 -I orders_near_constraints.py mesh.msh orders.txt c1.h5 [c2.h5 ...] [--set touching\|minimal] [--high 3] [--low 1]`. Prints the P3 count and the resulting FE nodes and DOFs. |
| `remap_constraints.py` | Reuse constraint files on a bigger mesh that contains all their nodes (e.g. the two-ring mesh inside the full box): `python3 -I remap_constraints.py old.msh new.msh out_dir c1.h5 [...]` matches nodes by position and adds `local2global`. Needs `h5import`; gmsh 2.2 only. |
| `run_cases.py` | New variants `option2_touching` and `option2_minimal`: write the run's `orders.txt` and turn on the switch and `reorder_nodes`. |
| `configs/mixed_order.json` | The 3D indorelax setup with the touching orders. |

## Open issues and next steps

- **Shark full box (`shark_full_box_cubic`)** was not run. The dataset has only the mesh,
  the two-ring ids and the winding numbers, not the fitting and Laplacian constraint files.
  With them, run `orders_near_constraints.py` (and `remap_constraints.py` if the constraints
  were written for the two-ring mesh), then the three variants as above.
- **Validity-form cost of P1 elements.** It is now the largest per-iteration cost with
  touching, because each P1 element is handled as a cubic. For a P1 element det J is
  constant, so its AMIPS term and certificate are closed-form. Treating P1 elements
  natively (no elevation, no subdivision tree) should cut assembly and Hessian time roughly
  in proportion to the P1 share (73% of the full box).
- **Why minimal converges slowly.** Probably the P1 elements that touch the surface at a
  vertex or edge. They stay straight, so the curved neighbours have less room, and min b/J0
  gets small (5e-9 on the two-ring run). Not investigated further: touching is the
  recommended set.
- **Small 2D meshes** (241943, 210843) lose 6–10% energy with touching. A second ring of P3
  elements, or growing the P3 set where the energy is concentrated, would likely recover it.
- **Tolerance.** Half of the Newton iterations change the energy by less than 0.01%. A
  looser `rel_grad_norm_tol`, or an energy-change stopping criterion, could roughly halve
  every solve, for uniform and mixed alike.
- **Not supported.** Bernstein orders other than 1 and one higher order (see "Why only
  orders 1 and 3"); the baseline conservative checks (`check_inversion` without option 2)
  with mixed orders; shape derivatives. There are no unit tests; the checks are the
  self-test, the FD check and the runs above.
