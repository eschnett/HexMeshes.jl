# Changelog

## 2.3.0

### Added: single-excision mortar meshes

`make_one_hole_ball_mortar_mesh` (3D) and `make_one_hole_disk_mortar_mesh`
(2D) — the single-excision analogs of the 2.2.0 two-hole mortar meshes: a
ball/disk `|x| ≤ R2` with ONE hole of radius `R1` at the origin, wrapped in a
fine cubed-sphere/-circle and coupled to a coarse axis-aligned fill via the
split-face mortar machinery.

Because the single hole is centred, its cube/square is symmetric (`[-L,L]^D`,
no 2:1 cuboid, no seam, no separation `d`), which makes this a *simpler* mesh
than the two-hole version: **every** cube↔fill face is coincident (all
same-face mortars — no split-face links there), and **`M_f` has no parity
constraint** (the two-hole "`M_f` even" requirement came only from the
half-separation `L = d/2`). 44 patches in 3D, 20 in 2D. The fine near-hole
resolution `M` decouples from the coarse far-field `M_f`; `R2 = Inf` gives a
compactified i⁰ outer boundary.

## 2.2.0

### Added: mortar binary-excision meshes

`make_two_hole_ball_mortar_mesh` (3D) and `make_two_hole_disk_mortar_mesh`
(2D) — binary-excision domains (`|x| ≤ R2` with two holes of radius `R1`
centred at `(±d/2, …)`) that replace the conforming O-grid of
`make_two_hole_ball_mesh` / `make_two_hole_disk_mesh` (trilinear-hex frustums /
bilinear-quad butterfly) with a coarse axis-aligned **mortar fill**.

Each hole is wrapped by `Inflation` patches out to a cube/square of half-side
`L = d/2` (which touch at `x = 0`); the gap to the big cube/square `[-A,A]ᴰ` is
filled by a `3ᴰ` grid of coarse `Cubic` boxes (minus the central cell); an
outer `Inflation` + `Shell` cubed-sphere ring maps out to `R2` (compactified
i⁰ when `R2 = Inf`). 50 patches in 3D, 24 in 2D.

This decouples the fine near-hole resolution `M` from a coarse far-field
resolution `M_f`: the cube↔fill seams are the only hanging-node interfaces
(expressed with the 2.1.0 split-face links — the `±x` ends as coincident-face
mortars, the other sides as unions of the two holes' faces), while fill↔fill,
fill↔inflation, and the outer interfaces stay resolution-matched. `M_f` must be
even (the fill spacing `d/M_f` must resolve the half-separation `L = d/2`); the
big-cube/square half-side `A` is snapped to the fill grid.

## 2.1.0

### Added: split-face (one-to-many) skeleton links

A skeleton block face may now be split among several neighbour block faces
(aligned full-to-sub: a coarse face is the exact union of finer blocks' faces
meeting at shared block corners, with arbitrary p:q resolution within each
piece). New internal `nonconforming_sublink(np, nf, o; self_rect, nbr_rect)`
builder and the reference meshes `make_split_quad_mesh` /
`make_split_hex_mesh`. The skeleton's `faces` table is now a
`Matrix{Vector{FaceLink}}` (a list of links per face); the `*_link`
constructors return one-element lists, so existing builders are unchanged.
The `Mesh` / `MortarTable` / `MortarSegment` types are unchanged — the
sub-region offset is baked into each segment's element-local parametric
rectangles.

## 2.0.0

A naming and API cleanup. Every mesh constructor now ends in `_mesh`, and the
2D and 3D members of each family share a stem so analogous meshes are easy to
find.

### Breaking: renamed mesh constructors

| Old name                  | New name                       |
|---------------------------|--------------------------------|
| `make_uniform_line`       | `make_uniform_line_mesh`       |
| `make_uniform_quad`       | `make_uniform_quad_mesh`       |
| `make_uniform_hex`        | `make_uniform_hex_mesh`        |
| `make_warped_uniform_hex` | `make_warped_uniform_hex_mesh` |
| `make_radial_shell_mesh`  | `make_shell_mesh`              |
| `make_two_hole_mesh`      | `make_two_hole_disk_mesh`      |
| `make_two_ball_mesh`      | `make_two_hole_ball_mesh`      |
| `make_nonconforming_quad` | `make_nonconforming_quad_mesh` |
| `make_nonconforming_hex`  | `make_nonconforming_hex_mesh`  |

Unchanged: `make_cubed_square_mesh`, `make_cubed_cube_mesh`,
`make_inflated_square_mesh`, `make_inflated_cube_mesh`, `make_annulus_mesh`.

### Breaking: renamed accessors

The mesh count accessors now share the `n_*` convention already used by
`n_elements`, `n_mortar_faces`, and `n_orientations`:

| Old name         | New name           |
|------------------|--------------------|
| `nv(mesh)`       | `n_vertices(mesh)` |
| `npatches(mesh)` | `n_patches(mesh)`  |

New: `n_elements(mesh)` returns the mesh-level cell count (the `mesh.Ne` field),
completing the `n_vertices` / `n_patches` / `n_elements` trio. The existing
`n_elements(::PatchDesc)` (per-patch cell count) is unchanged.

### Breaking: removed symbols

- Deprecated builder aliases `make_line_mesh`, `make_quad_mesh`,
  `make_cubical_mesh` — use the `make_uniform_*_mesh` builders.
- Deprecated type aliases `LineMesh`, `QuadMesh`, `HexMesh` — use `Mesh{1}`,
  `Mesh{2}`, `Mesh{3}`.
- Deprecated 3-argument `patch_to_global(mesh, patch_index, ξ)` and
  `global_to_patch(mesh, patch_index, p)` — pass the descriptor directly:
  `patch_to_global(mesh.patch_desc[patch_index], ξ)`.
- Deprecated `invert_element_map` (1D/2D/3D) — no direct replacement. For
  point→`(element, ξ)` use `locate_point(mesh, p)`, which returns the analytic
  patch-parameter ξ. If you specifically need the (bi/tri)linear corner-map
  inverse, copy the Newton iteration into your own code.
- `OrientationGroup` / `n_orientations` are no longer exported — they had no
  in-package callers and only document the `MeshConnectivity` orientation
  encoding. Still reachable qualified as `HexMeshes.OrientationGroup` /
  `HexMeshes.n_orientations`.
- `make_compactified_shell_mesh` — redundant. Compactification is a uniform
  capability of the `R2 = Inf` argument; use `make_shell_mesh(T, R1, Inf, M)`
  (and likewise `R2 = Inf` on `make_annulus_mesh`, `make_inflated_square_mesh`,
  `make_inflated_cube_mesh`). Note the differing defaults: `make_shell_mesh`
  defaults `M_r = M` and `inner_bc = :excision`, whereas the old builder
  required `M_r` and defaulted `inner_bc = :dirichlet` — pass `inner_bc`
  explicitly to reproduce the old behaviour.

### Internal

- 3D core source files renamed for symmetry with their `_1d` / `_2d` siblings:
  `builders.jl` → `builders_3d.jl`, `geometry.jl` → `geometry_3d.jl`,
  `queries.jl` → `queries_3d.jl`. Shape-specific files now track their builders:
  `radial_shell.jl` → `shell.jl`, `two_hole.jl` → `two_hole_disk.jl`,
  `two_ball.jl` → `two_hole_ball.jl` (plus their `*_tables.jl` and
  `dev/gen_*.jl` generators). Test file `test_mesh.jl` → `test_mesh_3d.jl`.
- The boundary-condition `Symbol → bdry`-tag mapping is now a single shared
  helper (`_bc_tag` in `skeleton.jl`); the `make_inflated_*_mesh` builders no
  longer carry their own inline copies. As a side effect, `outer_bc = :excision`
  (alias `:outflow`, `bdry = 8`) is now accepted by `make_inflated_square_mesh`
  too — previously only `make_inflated_cube_mesh` allowed it.

### Known gaps

- There is no 1D/2D analog of `make_warped_uniform_hex_mesh`.
