# Changelog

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
