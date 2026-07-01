"""
    HexMeshes

Topology, parametric geometry, and host-side queries for conforming
tensor-product (line / quad / hex) meshes in `D = 1, 2, 3` spatial
dimensions. The core type is `Mesh{D, T}`.

Decoupled from any particular element / quadrature / operator type —
those live in downstream packages.

# Mesh families

| Family          | 1D                       | 2D                             | 3D                            |
|-----------------|--------------------------|--------------------------------|-------------------------------|
| Uniform         | `make_uniform_line_mesh` | `make_uniform_quad_mesh`       | `make_uniform_hex_mesh`       |
| Warped uniform  | n/a                      | n/a                            | `make_warped_uniform_hex_mesh`|
| Cubed           | n/a                      | `make_cubed_square_mesh`       | `make_cubed_cube_mesh`        |
| Inflated        | n/a                      | `make_inflated_square_mesh`    | `make_inflated_cube_mesh`     |
| Shell           | n/a                      | `make_annulus_mesh`            | `make_shell_mesh`             |
| Binary excision | n/a                      | `make_two_hole_disk_mesh`      | `make_two_hole_ball_mesh`     |
| Binary (mortar) | n/a                      | `make_two_hole_disk_mortar_mesh` | `make_two_hole_ball_mortar_mesh` |
| Asymmetric (mortar) | n/a                  | `make_asymmetric_two_hole_disk_mortar_mesh` | `make_asymmetric_two_hole_ball_mortar_mesh` |
| Single (mortar) | n/a                      | `make_one_hole_disk_mortar_mesh` | `make_one_hole_ball_mortar_mesh` |
| Non-conforming  | n/a                      | `make_nonconforming_quad_mesh` | `make_nonconforming_hex_mesh` |

The round `inflated_*` meshes are the *cubed sphere* (a.k.a. the
*O-grid* / *butterfly* mesh in CFD); `cubed_*` is the same multiblock
topology kept rectilinear. Compactification is not a separate mesh:
pass `R2 = Inf` to `make_shell_mesh` / `make_annulus_mesh` /
`make_inflated_square_mesh` / `make_inflated_cube_mesh` to place the
outer face at spatial infinity i⁰.

# Storage layout

Every `Mesh{D, T}` carries:

* `conn :: MeshConnectivity{D, MI, MI8}` — kernel-resident
  `(neighbour, neighbour_face, orientation, bdry)`, each `(2D, Ne)`.
* `vertex_coords :: Matrix{T}` of shape `(D, Nv)` — host-only.
* `vertex_idx :: Matrix{Int}` of shape `(2^D, Ne)` — host-only.
* `patch_desc :: Vector{PatchDesc{D, T}}` — one entry per patch in
  the multi-block topology.
* `patch_id :: Vector{Int32}` of length `Ne`, `patch_idx :: Matrix{Int32}`
  of shape `(D, Ne)`, `patch_element_offset :: Vector{Int}` — per-element
  patch metadata supporting `O(1)` analytic point location and
  analytic-Jacobian dispatch in `make_geometry`.

This package is pure-CPU: no `KernelAbstractions`, no `Adapt`. The
GPU-migration code (`to_device`, `Adapt.adapt_structure` rules) and
the operator-aware `MeshGeometry` type live downstream.
"""
module HexMeshes

using LinearAlgebra
using StaticArrays

# Patch-descriptor types: `PatchKind` enum + `PatchCubic` / `PatchWedge`
# / `PatchInflation` / `PatchShell` + the packed `PatchDesc{D, T}`
# union. Must be loaded before `topology.jl` because `Mesh{D, T}` now
# carries `patch_desc :: Vector{PatchDesc{D, T}}`.
include("patches.jl")
# Topology types — parametric `Mesh{D, T}` and `MeshConnectivity{D, …}`.
include("topology.jl")
# Unified D-generic skeleton builder: `SkeletonMesh{D, T}`, `FaceLink`,
# `_skeleton_to_mesh`, the per-patch parametric vertex map
# `_patch_vertex_position`, and the direction vectors. Internal-only.
include("skeleton.jl")
# Non-conforming block interfaces: exact rational element-face overlap
# topology (`_face_overlaps`, `_axis_overlaps`, orientation decomposition)
# feeding the `MortarTable`. Internal-only.
include("nonconforming.jl")
# Analytic per-element position + Jacobian for `Inflation` / `Shell`
# patches (both 2D and 3D); used by downstream `make_geometry`.
include("patch_jacobian.jl")
# Multi-patch mesh builders (skeleton + topology only). Analytic patch
# maps / locators live in `queries.jl` / `queries_2d.jl`.
include("builders_3d.jl")         # 3D `make_uniform_hex_mesh`, `make_cubed_cube_mesh`
include("inflated_cube.jl")       # 3D `make_inflated_cube_mesh`
include("shell.jl")               # 3D `make_shell_mesh` (BH excision)
# 3D pure geometric maps: `trilinear_shape`/`_dshape`/`_map`/`_jacobian`.
include("geometry_3d.jl")
# 3D host-side queries: `element_vertices`, `locate_point`,
# `lagrange_basis`, `tensor_interp`,
# `interpolate_field`, plus the analytic patch ↔ global maps
# (`patch_to_global`, `global_to_patch`, `locate_patch`,
# `locate_element_in_patch`).
include("queries_3d.jl")
# 1D linear shape functions: `linear_shape`/`_dshape`/`_map`/`_jacobian`.
include("geometry_1d.jl")
# 1D `make_uniform_line_mesh(T, M, x0, x1)`.
include("builders_1d.jl")
# 1D host-side queries.
include("queries_1d.jl")
# 2D bilinear shape functions: `bilinear_shape`/`_dshape`/`_map`/`_jacobian`.
include("geometry_2d.jl")
# 2D builders: `make_uniform_quad_mesh` (single-patch direct) and
# `make_cubed_square_mesh` (5-patch via the unified D-generic skeleton).
include("builders_2d.jl")
# 2D `make_inflated_square_mesh`.
include("inflated_square.jl")
# 2D `make_annulus_mesh` (pure shell ring; 2D analog of `shell.jl`).
include("annulus.jl")
# 2D `make_two_hole_disk_mesh` (disk with two circular holes; binary excision).
include("two_hole_disk.jl")
# 2D `make_two_hole_disk_mortar_mesh` (binary excision with a coarse mortar
# fill instead of the conforming butterfly O-grid). Reuses `inflated_square.jl`'s
# `_INFLATION_NEIGHBOUR_2D` outer wiring, so include it after both.
include("two_hole_disk_mortar.jl")
# 2D `make_one_hole_disk_mortar_mesh` (single-excision analog; one centred
# hole). Reuses `two_hole_disk_mortar.jl`'s `_HOLE_INFL_TANGENTIAL_2D`, so
# include it after that.
include("one_hole_disk_mortar.jl")
# Shared grid/parameter derivation for the asymmetric two-hole mortar meshes
# (`_mortar_band_params`); included before both so 2D and 3D can call it.
include("asymmetric_two_hole_mortar_common.jl")
# 2D `make_asymmetric_two_hole_disk_mortar_mesh` (binary excision with
# DIFFERENT radii / positions). Reuses `two_hole_disk_mortar.jl`'s
# `_HOLE_INFL_TANGENTIAL_2D` and `inflated_square.jl`'s `_INFLATION_NEIGHBOUR_2D`.
include("asymmetric_two_hole_disk_mortar.jl")
# 3D `make_two_hole_ball_mesh` (ball with two spherical holes; binary excision).
include("two_hole_ball.jl")
# 3D `make_two_hole_ball_mortar_mesh` (binary excision with a coarse mortar
# fill instead of the conforming frustum O-grid). Reuses `inflated_cube.jl`'s
# `_INFLATION_NEIGHBOUR` outer wiring, so include it after both.
include("two_hole_ball_mortar.jl")
# 3D `make_one_hole_ball_mortar_mesh` (single-excision analog; one centred
# hole). Reuses `two_hole_ball_mortar.jl`'s `_HOLE_INFL_TANGENTIAL`, so include
# it after that.
include("one_hole_ball_mortar.jl")
# 3D `make_asymmetric_two_hole_ball_mortar_mesh` (binary excision with
# DIFFERENT radii / positions). Reuses `two_hole_ball_mortar.jl`'s
# `_HOLE_INFL_TANGENTIAL` and `inflated_cube.jl`'s `_INFLATION_NEIGHBOUR`.
include("asymmetric_two_hole_ball_mortar.jl")
# Reference builders for non-conforming block interfaces
# (`make_nonconforming_quad_mesh`, `make_nonconforming_hex_mesh`).
include("nonconforming_builders.jl")
# 2D host-side queries + 2D analytic patch maps.
include("queries_2d.jl")
# Host-side Jacobian-based mesh-quality diagnostics (`mesh_quality`).
include("quality.jl")
# Region classification for adaptive per-region refinement (`element_region`).
include("regions.jl")

export
    # Topology
    Mesh, MeshConnectivity, n_vertices, n_patches,
    # Non-conforming interfaces
    MortarSegment, MortarTable, n_mortar_faces, is_conforming, mortar_segments,
    mortar_orientation_axes, mortar_interface_groups, assert_nested_mortar,
    # Patch-descriptor types + the dimension-neutral PatchKind enum.
    # `Cubic` / `Wedge` / `Inflation` / `Shell` are the four geometric
    # families a `PatchDesc{D, T}` may carry; constructors take one of
    # the variant types and zero-initialise the others.
    PatchKind, Cubic, Wedge, Inflation, Shell, WarpedCubic, BilinearQuad,
    TrilinearHex,
    PatchCubic, PatchWedge, PatchInflation, PatchShell, PatchWarpedCubic,
    PatchBilinearQuad, PatchTrilinearHex,
    PatchDesc,
    dims, n_elements,
    # Public mesh constructors. Every constructor ends in `_mesh`; the
    # 2D / 3D analogs of each family share a stem (`*_square`/`*_cube`,
    # `annulus`/`shell`, `two_hole_disk`/`two_hole_ball`).
    make_uniform_line_mesh, make_uniform_quad_mesh, make_uniform_hex_mesh,
    make_warped_uniform_hex_mesh,
    make_cubed_square_mesh, make_inflated_square_mesh, make_annulus_mesh,
    make_two_hole_disk_mesh, make_two_hole_disk_mortar_mesh,
    make_one_hole_disk_mortar_mesh,
    make_asymmetric_two_hole_disk_mortar_mesh,
    make_cubed_cube_mesh, make_inflated_cube_mesh, make_two_hole_ball_mesh,
    make_two_hole_ball_mortar_mesh, make_one_hole_ball_mortar_mesh,
    make_asymmetric_two_hole_ball_mortar_mesh,
    make_shell_mesh,
    # Non-conforming reference builders
    make_nonconforming_quad_mesh, make_nonconforming_hex_mesh,
    make_split_quad_mesh, make_split_hex_mesh,
    # Host-side queries
    element_vertices, locate_point, interpolate_field,
    default_tol,
    # Mesh-quality diagnostics
    mesh_quality, mesh_quality_report, select_quality_mesh,
    # Region classification for adaptive refinement
    REGIONS, element_region, regional_reduce,
    # Analytic patch ↔ global coordinate maps and point location
    patch_to_global, global_to_patch,
    locate_patch, locate_element_in_patch,
    # Pure geometric maps (useful for downstream `make_geometry`-style code)
    trilinear_shape, trilinear_dshape, trilinear_map, trilinear_jacobian,
    # 1D analogs
    linear_shape, linear_dshape, linear_map, linear_jacobian,
    # 2D analogs
    bilinear_shape, bilinear_dshape, bilinear_map, bilinear_jacobian,
    lagrange_basis, lagrange_basis_deriv, tensor_interp,
    tensor_interp_grad, element_point_and_jac

end # module HexMeshes
