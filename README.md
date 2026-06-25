# HexMeshes.jl

Conforming meshes in 1, 2, and 3 dimensions. The mesh cells are
hexahedral (distorted cubes) in 3d and quadrilateral (distorted
squares) in 2d. "Conforming" means that the cells' faces match up
nicely.

[![CI](https://github.com/eschnett/HexMeshes.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/eschnett/HexMeshes.jl/actions/workflows/CI.yml)
[![Documentation](https://github.com/eschnett/HexMeshes.jl/actions/workflows/docs.yml/badge.svg)](https://eschnett.github.io/HexMeshes.jl/)

## Details

This package provides functions to construct meshes from skeletons. It
provides data structures to store the topology and geometry of the
meshes as well the connectivity of the cell faces. These data
structures are optimized for CPUs, with the intent that mesh cells can
be independently processed by a GPU.

There exist no good open-source packages that create unstructured
hexahedral meshes from scratch. (This is different from simplicial
meshes, where there are known algorithms to create high-quality meshes
from scratch, e.g. via a Delaunay triangulation.) Consequently, the
meshes provided here are created by refining a user-defined *skeleton
mesh*.

## Supported meshes

Every constructor returns a `Mesh{D, T}` and is named `make_<family>_<shape>_mesh`,
where the 2D and 3D members of each family share a stem.

| Family          | 1D                       | 2D                             | 3D                             | Domain                              |
|-----------------|--------------------------|--------------------------------|--------------------------------|-------------------------------------|
| Uniform         | `make_uniform_line_mesh` | `make_uniform_quad_mesh`       | `make_uniform_hex_mesh`        | single distorted box `[x0, x1]ᴰ`    |
| Warped uniform  | —                        | —                              | `make_warped_uniform_hex_mesh` | box with a sinusoidal coordinate warp |
| Cubed           | —                        | `make_cubed_square_mesh`       | `make_cubed_cube_mesh`         | square / cube, central block + wedges |
| Inflated        | —                        | `make_inflated_square_mesh`    | `make_inflated_cube_mesh`      | solid disk / ball (`r ≤ R2`)        |
| Shell           | —                        | `make_annulus_mesh`            | `make_shell_mesh`              | hollow ring / spherical shell (`R1 ≤ r ≤ R2`) |
| Binary excision | —                        | `make_two_hole_disk_mesh`      | `make_two_hole_ball_mesh`      | disk / ball with two round holes    |
| Binary (mortar) | —                        | `make_two_hole_disk_mortar_mesh` | `make_two_hole_ball_mortar_mesh` | disk / ball with two holes, coarse mortar fill (fine `M` ↔ coarse `M_f`) |
| Single (mortar) | —                        | `make_one_hole_disk_mortar_mesh` | `make_one_hole_ball_mortar_mesh` | disk / ball with one centred hole, coarse mortar fill |
| Non-conforming  | —                        | `make_nonconforming_quad_mesh` | `make_nonconforming_hex_mesh`  | two blocks meeting at a hanging-node interface |

### Standard terminology

The round `inflated_*` meshes are the **cubed sphere** (Sadourny 1972;
Ronchi, Iacono & Paolucci 1996, *"The 'Cubed Sphere'"*), known in CFD
meshing tools as the **O-grid** or **butterfly** mesh: a Cartesian core
block ringed by curved blocks so a disk/ball is meshed without a centre
singularity. The `cubed_*` meshes use the same multiblock topology kept
rectilinear (flat faces).

### Compactification (reaching spatial infinity)

Compactification is *not* a separate mesh type. Pass `R2 = Inf` to
`make_shell_mesh`, `make_annulus_mesh`, `make_inflated_square_mesh`, or
`make_inflated_cube_mesh` to place the outer face at spatial infinity i⁰
via the radial map `r(a) = R1 / (1 − a)`. For example,
`make_shell_mesh(Float64, R1, Inf, M)` is a compactified spherical shell.

## 2D mesh examples

### Uniform quad mesh
![Uniform quad](docs/src/figures/mesh_uniform_quad.png)

### Cubed square mesh
![Cubed square](docs/src/figures/mesh_cubed_square.png)

### Inflated square mesh
![Inflated square](docs/src/figures/mesh_inflated_square.png)

### Two-hole disk mesh
![Two-hole disk, separated](docs/src/figures/mesh_two_hole_disk.png)
![Two-hole disk, touching](docs/src/figures/mesh_two_hole_disk_touching.png)

### Two-hole disk mortar mesh
Same binary-excision domain as the two-hole disk, but the conforming
butterfly O-grid is replaced by a coarse axis-aligned fill coupled through
non-conforming **mortar** interfaces. This lets the fine near-hole resolution
`M` decouple from the coarse far-field resolution `M_f` (here `M = 8`,
`M_f = 4`) and removes all curved connecting blocks.
![Two-hole disk mortar](docs/src/figures/mesh_two_hole_disk_mortar.png)

### One-hole disk mortar mesh
The single-excision analog: one centred hole. The symmetric hole-square makes
every square↔fill edge coincident (no split-face links there), and `M_f` has
no parity constraint (here `M = 8`, `M_f = 4`).
![One-hole disk mortar](docs/src/figures/mesh_one_hole_disk_mortar.png)

## 3D mesh examples

### Two-hole ball mesh (z = 0 slice)
![Two-hole ball, separated](docs/src/figures/mesh_two_hole_ball_slice_separated.png)
![Two-hole ball, touching](docs/src/figures/mesh_two_hole_ball_slice_touching.png)

### Two-hole ball mortar mesh (z = 0 slice)
Same binary-excision domain as the two-hole ball, but the conforming
frustum O-grid is replaced by a coarse axis-aligned fill coupled through
non-conforming **mortar** interfaces. This lets the fine near-hole
resolution `M` decouple from the coarse far-field resolution `M_f` (here
`M = M_f = 4`) and removes all curved connecting blocks.
![Two-hole ball mortar](docs/src/figures/mesh_two_hole_ball_mortar_slice.png)

### One-hole ball mortar mesh (z = 0 slice)
The single-excision analog: one centred hole. The symmetric hole-cube makes
every cube↔fill face coincident, and `M_f` is unrestricted (here `M = 8`,
`M_f = 4`).
![One-hole ball mortar](docs/src/figures/mesh_one_hole_ball_mortar_slice.png)
