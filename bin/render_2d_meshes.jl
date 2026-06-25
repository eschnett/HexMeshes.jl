# Render PNG figures of the three 2D mesh families for the README.
#
# Run from the repository root:
#
#     julia --project=@. --eval 'include("bin/render_2d_meshes.jl"); render()'
#
# Outputs `docs/src/figures/mesh_*.png` (one per mesh family).
#
# Each element is drawn as a filled quad with its outline; the fill
# colour identifies the patch the element belongs to, so the
# 5-patch `cubed_square` and 9-patch `inflated_square` decompositions
# are visible at a glance. The trivial `uniform_quad` has one patch
# and so renders in a single colour.

using CairoMakie
using HexMeshes
using StaticArrays: SVector

# Discrete colormap with enough distinct entries for the 9-patch
# inflated_square mesh. `:tab10` (matplotlib's default categorical
# palette) gives 10 high-contrast colours.
const PATCH_COLORS = Makie.to_colormap(:tab10)

# Number of straight segments each element edge is drawn with. Element
# edges that lie on (or near) a curved patch boundary — the round disks,
# circular holes, and spherical outer boundary — are genuinely arcs of the
# analytic patch map, but a mesh element only stores its straight-line
# corners. Sampling the analytic map `patch_to_global` at `EDGE_SEGMENTS`
# points along each edge replaces the polygonal chords with a smooth curve.
const EDGE_SEGMENTS = 12

# Reference-space box `[ξlo, ξhi] ⊆ [0, 1]^D` of element `e` within its
# owning patch. `patch_to_global(pd, ξ)` maps this box's interior to the
# element's curved geometry, so sampling it gives points exactly on the
# analytic patch surface (the mesh's straight-edged corners are the box
# corners).
function elem_ref_box(mesh::HexMeshes.Mesh{D, T}, e::Integer) where {D, T}
    pd = mesh.patch_desc[mesh.patch_id[e]]
    d  = dims(pd)
    ξlo = ntuple(ax -> T(mesh.patch_idx[ax, e] - 1) / T(d[ax]), D)
    ξhi = ntuple(ax -> T(mesh.patch_idx[ax, e])     / T(d[ax]), D)
    return pd, ξlo, ξhi
end

# Walk the four corners of a reference rectangle in `(u, v)` fraction space
# (Gmsh winding (0,0)→(1,0)→(1,1)→(0,1)), subdividing each edge into
# `EDGE_SEGMENTS` pieces, and evaluate `ξ_at(u, v) → SVector` through
# `project` to collect the curved outline as `Point2f`s.
function curved_outline(ξ_at, project)
    corners = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    pts = Point2f[]
    for c in 1:4
        a = corners[c]
        b = corners[mod1(c + 1, 4)]
        for s in 0:(EDGE_SEGMENTS - 1)           # open interval: next edge adds b
            t = s / EDGE_SEGMENTS
            u = a[1] + (b[1] - a[1]) * t
            v = a[2] + (b[2] - a[2]) * t
            push!(pts, project(ξ_at(u, v)))
        end
    end
    return pts
end

# Draw `mesh` into `ax`. Each element is filled with a colour keyed by
# its `patch_id`, and outlined with a thin black stroke so the
# element-level subdivision stays visible inside each patch. Element edges
# follow the analytic patch geometry, so curved patches render as smooth
# arcs rather than polygons.
function plot_mesh!(ax, mesh::HexMeshes.Mesh{2, T}) where {T}
    for e in 1:mesh.Ne
        pd, ξlo, ξhi = elem_ref_box(mesh, e)
        ξ_at = (u, v) -> SVector{2, T}(ξlo[1] + (ξhi[1] - ξlo[1]) * u,
                                       ξlo[2] + (ξhi[2] - ξlo[2]) * v)
        pts = curved_outline(ξ_at, ξ -> let g = patch_to_global(pd, ξ)
            Point2f(g[1], g[2])
        end)
        c = PATCH_COLORS[mod1(mesh.patch_id[e], length(PATCH_COLORS))]
        poly!(ax, pts; color = c, strokecolor = (:black, 0.7), strokewidth = 0.6)
    end
    return ax
end

# Gmsh hex faces → 4 local corner indices, paired with the reference axis
# they hold fixed (`fixax`, at the box's `hi` end when `athi`) and the two
# axes that vary across the face. The corner indices match
# `HexMeshes`'s `_GMSH_CORNERS_3D` ordering.
const SLICE_FACES = (
    ((1, 4, 8, 5), 1, false, 2, 3),   # ξ₁ = lo
    ((2, 3, 7, 6), 1, true,  2, 3),   # ξ₁ = hi
    ((1, 2, 6, 5), 2, false, 1, 3),   # ξ₂ = lo
    ((4, 3, 7, 8), 2, true,  1, 3),   # ξ₂ = hi
    ((1, 2, 3, 4), 3, false, 1, 2),   # ξ₃ = lo
    ((5, 6, 7, 8), 3, true,  1, 2),   # ξ₃ = hi
)

# Draw the z = 0 cross-section of a 3D mesh: every element face whose four
# vertices lie on the plane z = 0 (|z| < tol), sampled along the analytic
# patch map and projected to (x, y), coloured by `patch_id`. A z = 0 face
# layer exists when the z-resolution is even (pass an even `M`); on these
# symmetric meshes z = 0 is a patch coordinate surface, so the whole sampled
# face stays on the plane. Faces shared across z = 0 are drawn from both
# sides (harmless).
function plot_slice_z0!(ax, mesh::HexMeshes.Mesh{3, T}; tol = 1.0e-9) where {T}
    vc = mesh.vertex_coords
    vi = mesh.vertex_idx
    for e in 1:mesh.Ne
        pd, ξlo, ξhi = elem_ref_box(mesh, e)
        for (fc, fixax, athi, v1, v2) in SLICE_FACES
            vs = (vi[fc[1], e], vi[fc[2], e], vi[fc[3], e], vi[fc[4], e])
            all(v -> abs(vc[3, v]) < tol, vs) || continue
            ξf = athi ? ξhi[fixax] : ξlo[fixax]
            ξ_at = (u, v) -> SVector{3, T}(ntuple(3) do ax
                ax == fixax ? ξf :
                ax == v1    ? ξlo[v1] + (ξhi[v1] - ξlo[v1]) * u :
                              ξlo[v2] + (ξhi[v2] - ξlo[v2]) * v
            end)
            pts = curved_outline(ξ_at, ξ -> let g = patch_to_global(pd, ξ)
                Point2f(g[1], g[2])
            end)
            c = PATCH_COLORS[mod1(mesh.patch_id[e], length(PATCH_COLORS))]
            poly!(ax, pts; color = c, strokecolor = (:black, 0.7), strokewidth = 0.6)
        end
    end
    return ax
end

function render(out_dir::AbstractString = joinpath(@__DIR__, "..", "docs", "src", "figures");
                  fig_size = (480, 480))
    mkpath(out_dir)
    T = Float64

    # ── uniform_quad ──────────────────────────────────────────────
    # Single Cubic patch on the unit square. Default 8×8 grid is dense
    # enough to read the regular tensor-product structure.
    mesh_uq = make_uniform_quad_mesh(T, 8, T(0), T(1))
    fig_uq  = Figure(; size = fig_size)
    ax_uq   = Axis(fig_uq[1, 1];
                   title  = "make_uniform_quad_mesh (M = 8)",
                   xlabel = "x", ylabel = "y",
                   aspect = DataAspect())
    plot_mesh!(ax_uq, mesh_uq)
    save(joinpath(out_dir, "mesh_uniform_quad.png"), fig_uq)

    # ── cubed_square ──────────────────────────────────────────────
    # 5 patches: 1 inner Cubic + 4 inflations interpolating the square's
    # edges out to (±1, ±1). M = 6 gives a moderately dense view.
    mesh_cs = make_cubed_square_mesh(T, 6, T(0.3))
    fig_cs  = Figure(; size = fig_size)
    ax_cs   = Axis(fig_cs[1, 1];
                   title  = "make_cubed_square_mesh (M = 6, R = 0.3)",
                   xlabel = "x", ylabel = "y",
                   aspect = DataAspect())
    plot_mesh!(ax_cs, mesh_cs)
    save(joinpath(out_dir, "mesh_cubed_square.png"), fig_cs)

    # ── inflated_square ───────────────────────────────────────────
    # 9 patches: 1 inner Cubic + 4 Inflation + 4 Shell. The shell ring
    # is annular, so the outer disk |x| ≤ R2 is fully resolved.
    mesh_is = make_inflated_square_mesh(T, T(0.1), T(0.3), T(1.0), 6)
    fig_is  = Figure(; size = fig_size)
    ax_is   = Axis(fig_is[1, 1];
                   title  = "make_inflated_square_mesh (L = 0.1, R1 = 0.3, R2 = 1.0, M = 6)",
                   xlabel = "x", ylabel = "y",
                   aspect = DataAspect())
    plot_mesh!(ax_is, mesh_is)
    save(joinpath(out_dir, "mesh_inflated_square.png"), fig_is)

    # ── two_hole ──────────────────────────────────────────────────
    # 28 patches: a disk |x| ≤ R2 with two circular holes (radius R1)
    # centred at (±d/2, 0). 8 hole-inflation + 8 "butterfly" BilinearQuad
    # + 6 outer-inflation + 6 shell patches. Holes are far apart relative
    # to the hole-square half-side so the seam blocks stay well-shaped.
    mesh_th = make_two_hole_disk_mesh(T, T(1.0), T(16.0), T(8.0), 5;
                                 A = T(6.0), R_mid = T(9.0),
                                 M_h = 2, M_b = 2, M_i = 3, M_s = 5)
    fig_th  = Figure(; size = fig_size)
    ax_th   = Axis(fig_th[1, 1];
                   title  = "make_two_hole_disk_mesh (R1 = 1, R2 = 16, d = 8)",
                   xlabel = "x", ylabel = "y",
                   aspect = DataAspect())
    plot_mesh!(ax_th, mesh_th)
    save(joinpath(out_dir, "mesh_two_hole_disk.png"), fig_th)

    # ── two_hole_disk, :touching mode ─────────────────────────────
    # Close holes (R1 = 1, d = 4 ⇒ the hole squares meet at x = 0). The
    # two seam blocks are dropped → 26 patches, with valence-6 vertices
    # where the squares and the top/bottom spokes meet on the axis.
    mesh_tt = make_two_hole_disk_mesh(T, T(1.0), T(16.0), T(4.0), 5;
                                 A = T(6.0), R_mid = T(10.0),
                                 M_h = 2, M_b = 2, M_i = 3, M_s = 5,
                                 mode = :touching)
    fig_tt  = Figure(; size = fig_size)
    ax_tt   = Axis(fig_tt[1, 1];
                   title  = "make_two_hole_disk_mesh (R1 = 1, R2 = 16, d = 4, :touching)",
                   xlabel = "x", ylabel = "y",
                   aspect = DataAspect())
    plot_mesh!(ax_tt, mesh_tt)
    save(joinpath(out_dir, "mesh_two_hole_disk_touching.png"), fig_tt)

    # ── two_hole_disk_mortar ──────────────────────────────────────
    # Same binary-excision disk as two_hole_disk, but the conforming
    # butterfly O-grid is replaced by a coarse axis-aligned fill coupled
    # through non-conforming mortar interfaces: the fine near-hole resolution
    # `M` decouples from the coarse fill resolution `M_f`. Shows the two
    # excised circles, the coarse Cartesian fill, and the round outer
    # boundary. `M_f` must be even.
    mesh_dm = make_two_hole_disk_mortar_mesh(T, T(1.0), T(24.0), T(8.0), 8;
                                 A = T(10.0), R_mid = T(18.0),
                                 M_f = 4, M_h = 2, M_i = 2, M_s = 3)
    fig_dm  = Figure(; size = fig_size)
    ax_dm   = Axis(fig_dm[1, 1];
                   title  = "make_two_hole_disk_mortar_mesh (R1=1, R2=24, d=8, M=8, M_f=4)",
                   xlabel = "x", ylabel = "y", aspect = DataAspect())
    plot_mesh!(ax_dm, mesh_dm)
    save(joinpath(out_dir, "mesh_two_hole_disk_mortar.png"), fig_dm)

    # ── one_hole_disk_mortar ──────────────────────────────────────
    # Single-excision analog: one centred hole. The symmetric hole-square
    # makes every square↔fill edge coincident (no split-face links), and
    # M_f has no parity constraint. Fine near-hole M decouples from coarse M_f.
    mesh_om = make_one_hole_disk_mortar_mesh(T, T(1.0), T(16.0), 8;
                                 L = T(2.0), A = T(4.0), R_mid = T(10.0),
                                 M_f = 4, M_h = 2, M_i = 2, M_s = 3)
    fig_om  = Figure(; size = fig_size)
    ax_om   = Axis(fig_om[1, 1];
                   title  = "make_one_hole_disk_mortar_mesh (R1=1, R2=16, M=8, M_f=4)",
                   xlabel = "x", ylabel = "y", aspect = DataAspect())
    plot_mesh!(ax_om, mesh_om)
    save(joinpath(out_dir, "mesh_one_hole_disk_mortar.png"), fig_om)

    # ── two_hole_ball z = 0 slices (3D) ───────────────────────────
    # Cross-section of the 3D ball-with-two-spherical-holes at z = 0 (even M
    # so a face layer sits on the plane). Shows the two excised disks and the
    # round outer boundary — the 3D analog of the two_hole_disk figures.
    for (mode, dd, tag) in ((:separated, 8.0, "separated"), (:touching, 4.0, "touching"))
        mb = make_two_hole_ball_mesh(T, T(1.0), T(16.0), T(dd), 4;
                                A = T(6.0), R_mid = T(12.0),
                                M_h = 2, M_b = 2, M_i = 2, M_s = 4, mode = mode)
        fig = Figure(; size = fig_size)
        ax  = Axis(fig[1, 1];
                   title  = "make_two_hole_ball_mesh z=0 slice (R1=1, R2=16, d=$(dd), :$(mode))",
                   xlabel = "x", ylabel = "y", aspect = DataAspect())
        plot_slice_z0!(ax, mb)
        save(joinpath(out_dir, "mesh_two_hole_ball_slice_$(tag).png"), fig)
    end

    # ── two_hole_ball_mortar z = 0 slice (3D) ─────────────────────
    # Same binary-excision domain as two_hole_ball, but the conforming
    # frustum O-grid is replaced by a coarse axis-aligned fill coupled
    # through non-conforming mortar interfaces: the fine near-hole
    # resolution `M` decouples from the coarse fill resolution `M_f`. The
    # z = 0 slice shows the two excised disks, the coarse Cartesian fill,
    # and the round outer boundary. `M_f` must be even.
    mbm = make_two_hole_ball_mortar_mesh(T, T(1.0), T(24.0), T(8.0), 4;
                                A = T(10.0), R_mid = T(18.0),
                                M_f = 4, M_h = 2, M_i = 2, M_s = 3)
    fig_bm = Figure(; size = fig_size)
    ax_bm  = Axis(fig_bm[1, 1];
                  title  = "make_two_hole_ball_mortar_mesh z=0 slice (R1=1, R2=24, d=8, M=4, M_f=4)",
                  xlabel = "x", ylabel = "y", aspect = DataAspect())
    plot_slice_z0!(ax_bm, mbm)
    save(joinpath(out_dir, "mesh_two_hole_ball_mortar_slice.png"), fig_bm)

    # ── one_hole_ball_mortar z = 0 slice (3D) ─────────────────────
    # Single-excision analog: one centred spherical hole. Symmetric hole-cube
    # ⇒ all cube↔fill faces coincident; M_f unrestricted. Even M and M_f put a
    # face layer on z = 0. Shows the single excised disk, the coarse Cartesian
    # fill, and the round outer boundary.
    mbo = make_one_hole_ball_mortar_mesh(T, T(1.0), T(16.0), 8;
                                L = T(2.0), A = T(4.0), R_mid = T(12.0),
                                M_f = 4, M_h = 2, M_i = 2, M_s = 3)
    fig_bo = Figure(; size = fig_size)
    ax_bo  = Axis(fig_bo[1, 1];
                  title  = "make_one_hole_ball_mortar_mesh z=0 slice (R1=1, R2=16, M=8, M_f=4)",
                  xlabel = "x", ylabel = "y", aspect = DataAspect())
    plot_slice_z0!(ax_bo, mbo)
    save(joinpath(out_dir, "mesh_one_hole_ball_mortar_slice.png"), fig_bo)

    println("wrote 11 PNGs to ", out_dir)
    return out_dir
end
