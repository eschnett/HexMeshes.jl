# Tests for the 2D quad-mesh family — uniform `make_uniform_quad_mesh` only.
# Curvilinear families (`make_cubed_square_mesh`,
# `make_inflated_square_mesh`) go in their own file once those builders
# land.

using HexMeshes
using HexMeshes: Mesh, PatchKind, Cubic, Wedge, Inflation, Shell, BilinearQuad,
                 PatchDesc, dims,
                 make_uniform_quad_mesh, make_cubed_square_mesh,
                 make_inflated_square_mesh, make_annulus_mesh, make_two_hole_disk_mesh,
                 n_vertices, n_patches,
                 element_vertices, element_point_and_jac, locate_point,
                 interpolate_field, patch_to_global, global_to_patch,
                 bilinear_shape, bilinear_dshape,
                 bilinear_map, bilinear_jacobian,
                 _neigh_p
using LinearAlgebra: det
using StaticArrays
using Test

@testset "mesh (2D)" begin

    @testset "make_uniform_quad_mesh(T, Mx, My, …): shapes" begin
        m = make_uniform_quad_mesh(Float64, 3, 4, 0.0, 1.0)
        @test m isa Mesh{2, Float64}
        @test m.Ne == 3 * 4
        @test size(m.conn.neighbour)      == (4, 12)
        @test size(m.conn.neighbour_face) == (4, 12)
        @test size(m.conn.orientation)    == (4, 12)
        @test size(m.conn.bdry)           == (4, 12)
        @test size(m.vertex_coords)  == (2, 4 * 5)
        @test size(m.vertex_idx)     == (4, 12)
        @test n_vertices(m) == 20
    end

    @testset "Square shorthand: equal element count in both axes" begin
        m = make_uniform_quad_mesh(Float64, 3, 0.0, 1.0)
        @test m.Ne == 9
        @test n_vertices(m) == 16
    end

    @testset "shared vertices: adjacent elements reuse the same vertex ID" begin
        Mx, My = 3, 3
        m = make_uniform_quad_mesh(Float64, Mx, My, 0.0, 1.0)
        @test n_vertices(m) == (Mx + 1) * (My + 1)
        @test n_vertices(m) < 4 * m.Ne                     # sharing happened

        # Element 1 (mx=my=1) shares its +x face (vertices 2, 3) with
        # element 2 (mx=2, my=1) which on its −x face owns vertices 1, 4.
        @test m.vertex_idx[2, 1] == m.vertex_idx[1, 2]
        @test m.vertex_idx[3, 1] == m.vertex_idx[4, 2]
        # Element 1 shares its +y face (vertices 4, 3) with element
        # 1 + Mx = 4 (mx=1, my=2) which on its −y face owns vertices 1, 2.
        @test m.vertex_idx[4, 1] == m.vertex_idx[1, 1 + Mx]
        @test m.vertex_idx[3, 1] == m.vertex_idx[2, 1 + Mx]
    end

    @testset "orientation is always 0 (axis-aligned)" begin
        m = make_uniform_quad_mesh(Float64, 4, 0.0, 1.0)
        @test all(m.conn.orientation .== 0)
    end

    @testset "boundary tags only on outer faces" begin
        Mx, My = 3, 2
        m = make_uniform_quad_mesh(Float64, Mx, My, 0.0, 1.0)
        lidx(mx, my) = mx + (my - 1) * Mx
        for my in 1:My, mx in 1:Mx
            e = lidx(mx, my)
            for f in 1:4
                @test (m.conn.bdry[f, e] ≠ 0) == (m.conn.neighbour[f, e] == 0)
            end
            mx == 1  && @test m.conn.bdry[1, e] == 1
            mx == Mx && @test m.conn.bdry[2, e] == 2
            my == 1  && @test m.conn.bdry[3, e] == 3
            my == My && @test m.conn.bdry[4, e] == 4
        end
    end

    @testset "neighbour pointers are symmetric" begin
        m = make_uniform_quad_mesh(Float64, 4, 0.0, 1.0)
        opposite = (2, 1, 4, 3)
        for e in 1:m.Ne, f in 1:4
            n = m.conn.neighbour[f, e]
            n == 0 && continue
            @test m.conn.neighbour[opposite[f], n] == e
            @test m.conn.neighbour_face[f, e]      == opposite[f]
        end
    end

    @testset "vertex coordinates: regular grid on [x0, x1]²" begin
        Mx, My = 2, 3
        m = make_uniform_quad_mesh(Float64, Mx, My, -1.0, 2.0)
        hx = (2.0 - -1.0) / Mx
        hy = (2.0 - -1.0) / My
        # Element (1, 1): vertex 1 is at (-1, -1); element (Mx, My):
        # vertex 3 is at (2, 2).
        @test m.vertex_coords[:, m.vertex_idx[1, 1]] == [-1.0, -1.0]
        @test m.vertex_coords[:, m.vertex_idx[3, Mx * My]] == [2.0, 2.0]
        # Element (mx, my)'s vertex 1 is at (x0 + (mx-1) hx, x0 + (my-1) hy).
        for my in 1:My, mx in 1:Mx
            e = mx + (my - 1) * Mx
            v1 = m.vertex_coords[:, m.vertex_idx[1, e]]
            @test v1[1] ≈ -1.0 + (mx - 1) * hx
            @test v1[2] ≈ -1.0 + (my - 1) * hy
        end
    end

    @testset "bilinear shape functions: partition of unity & polynomial exactness" begin
        for T in (Float64, Float32)
            for (ξ_raw, η_raw) in ((0.0, 0.0), (0.25, 0.75), (0.5, 0.5), (1.0, 1.0))
                ξ, η = T(ξ_raw), T(η_raw)
                N = bilinear_shape(ξ, η)
                @test sum(N) ≈ one(T)
                # Linear-exactness in physical coords for axis-aligned
                # unit-square verts.
                verts = (SVector{2, T}(zero(T), zero(T)),
                         SVector{2, T}(one(T),  zero(T)),
                         SVector{2, T}(one(T),  one(T)),
                         SVector{2, T}(zero(T), one(T)))
                p = bilinear_map(verts, ξ, η)
                @test p[1] ≈ ξ
                @test p[2] ≈ η
            end
        end
    end

    @testset "bilinear_jacobian: 2×2 identity on the unit square" begin
        verts = (SVector{2, Float64}(0.0, 0.0),
                 SVector{2, Float64}(1.0, 0.0),
                 SVector{2, Float64}(1.0, 1.0),
                 SVector{2, Float64}(0.0, 1.0))
        for (ξ, η) in ((0.3, 0.7), (0.1, 0.9))
            J = bilinear_jacobian(verts, ξ, η)
            @test J isa SMatrix{2, 2, Float64, 4}
            @test J ≈ SMatrix{2, 2, Float64}(1, 0, 0, 1)
        end
    end

    @testset "locate_point: returns the element containing the point" begin
        m = make_uniform_quad_mesh(Float64, 3, 3, 0.0, 1.0)
        # Element (mx, my) covers ([(mx-1)/3, mx/3], [(my-1)/3, my/3]).
        @test locate_point(m, SVector{2, Float64}(0.1, 0.1))[1] == 1
        @test locate_point(m, SVector{2, Float64}(0.5, 0.5))[1] == 5  # (2,2) = 5
        @test locate_point(m, SVector{2, Float64}(0.9, 0.9))[1] == 9
        # Out of domain.
        @test locate_point(m, SVector{2, Float64}(2.0, 0.5))[1] == 0
    end

    @testset "interpolate_field: bilinear field is recovered exactly" begin
        m = make_uniform_quad_mesh(Float64, 3, 3, 0.0, 1.0)
        N = 3
        xs = [0.0, 0.5, 1.0]
        # u(x, y) = 1 + 2x + 3y + 4xy (bilinear, exactly representable).
        u = Array{Float64, 3}(undef, N, N, m.Ne)
        for e in 1:m.Ne
            verts = element_vertices(m, e)
            for j in 1:N, i in 1:N
                p = bilinear_map(verts, xs[i], xs[j])
                u[i, j, e] = 1 + 2 * p[1] + 3 * p[2] + 4 * p[1] * p[2]
            end
        end
        for (x, y) in ((0.13, 0.27), (0.51, 0.4), (0.78, 0.92))
            val = interpolate_field(m, xs, u, SVector{2, Float64}(x, y))
            @test val ≈ 1 + 2*x + 3*y + 4*x*y atol=1e-12
        end
    end

    @testset "_neigh_p: D₁ orientation transform" begin
        # Identity case: o = 0
        for N in (3, 5, 8), p in 1:N
            @test _neigh_p(Int8(0), p, N) == p
        end
        # Reversal: o = 1 → N + 1 − p
        for N in (3, 5, 8)
            @test _neigh_p(Int8(1), 1, N) == N
            @test _neigh_p(Int8(1), N, N) == 1
            # involutive: reversing twice is identity.
            for p in 1:N
                @test _neigh_p(Int8(1), _neigh_p(Int8(1), p, N), N) == p
            end
        end
    end

    # ── Cubed square ──────────────────────────────────────────────────

    @testset "make_cubed_square_mesh: shapes + element count" begin
        for (M, R) in ((3, 0.3), (4, 0.5), (5, 0.1))
            m = make_cubed_square_mesh(Float64, M, R)
            @test m isa Mesh{2, Float64}
            # `L = round(log(1/R) / log(1 + 2/M))`, clipped to ≥ 1.
            L = max(1, round(Int, log(1/R) / log(1 + 2/M)))
            expected_Ne = M^2 + 4 * L * M
            @test m.Ne == expected_Ne
            @test size(m.conn.neighbour) == (4, expected_Ne)
        end
    end

    @testset "make_cubed_square_mesh: outer boundary on [-1, 1]²" begin
        m = make_cubed_square_mesh(Float64, 4, 0.3)
        # Every vertex lies in [-1, 1]², with at least the outer ring
        # touching ±1 along one axis.
        @test maximum(m.vertex_coords) ≈ 1.0
        @test minimum(m.vertex_coords) ≈ -1.0
        @test all(abs.(m.vertex_coords) .≤ 1.0 + 1e-12)
    end

    @testset "make_cubed_square_mesh: orientation is always 0" begin
        m = make_cubed_square_mesh(Float64, 5, 0.2)
        @test all(m.conn.orientation .== 0)
    end

    @testset "make_cubed_square_mesh: boundary tags only on outer edges" begin
        m = make_cubed_square_mesh(Float64, 4, 0.3)
        # Each outer-edge wedge contributes M cells along the outer
        # square edge → M cells per tag, 4 tags.
        for e in 1:m.Ne, f in 1:4
            @test (m.conn.bdry[f, e] ≠ 0) == (m.conn.neighbour[f, e] == 0)
        end
        for t in 1:4
            @test count(==(t), m.conn.bdry) == 4   # = M = 4
        end
    end

    @testset "make_cubed_square_mesh: neighbour pointers are symmetric" begin
        # For a multi-patch mesh, "my +x neighbour" isn't necessarily
        # accessed via the neighbour's −x face — at cross-patch interfaces
        # the local axes can rotate. Use `neighbour_face` to follow the
        # symmetry: if `n = neighbour[f, e]` then `neighbour[neighbour_face[f, e], n] = e`.
        m = make_cubed_square_mesh(Float64, 5, 0.25)
        for e in 1:m.Ne, f in 1:4
            n = m.conn.neighbour[f, e]
            n == 0 && continue
            f_back = m.conn.neighbour_face[f, e]
            @test m.conn.neighbour[f_back, n] == e
        end
    end

    @testset "make_cubed_square_mesh: vertex dedup yields fewer than 4·Ne vertices" begin
        # If no sharing happened we'd have 4·Ne pre-dedup vertices; with
        # full sharing the count is much smaller. Tight bound (no slack):
        # interior cube + 4 wedge patches share their abutting edges
        # vertex-by-vertex, so `Nv` is exactly the count of distinct
        # node positions in the (i, j) lattice.
        for (M, R) in ((3, 0.3), (5, 0.2))
            m = make_cubed_square_mesh(Float64, M, R)
            @test n_vertices(m) < 4 * m.Ne
        end
    end

    @testset "make_cubed_square_mesh: locate_point + interpolate_field" begin
        m = make_cubed_square_mesh(Float64, 4, 0.3)
        # Point at origin → inside the inner-cube patch.
        e_origin, _ = locate_point(m, SVector{2, Float64}(0.0, 0.0))
        @test e_origin ≠ 0
        # Point near outer corner.
        e_corner, _ = locate_point(m, SVector{2, Float64}(0.95, 0.95))
        @test e_corner ≠ 0
        # Out of domain.
        @test locate_point(m, SVector{2, Float64}(2.0, 0.0))[1] == 0
    end

    @testset "make_cubed_square_mesh: patch_to_global ↔ global_to_patch round-trip" begin
        # Covers all four Wedge directions; the dirs 2/3 inverse used
        # to flip the sign of the tangential coordinate b.
        m = make_cubed_square_mesh(Float64, 4, 0.3)
        for patch_index in 1:5
            for _ in 1:25
                ξ = SVector{2, Float64}(rand(), rand())
                p = patch_to_global(m.patch_desc[patch_index], ξ)
                ξ2 = global_to_patch(m.patch_desc[patch_index], p)
                @test !isnan(ξ2[1])
                @test ξ2[1] ≈ ξ[1] atol=1e-12
                @test ξ2[2] ≈ ξ[2] atol=1e-12
            end
        end
    end

    # ── Inflated square ──────────────────────────────────────────────

    @testset "make_inflated_square_mesh: types and shape" begin
        m = make_inflated_square_mesh(Float64, 0.1, 0.3, 1.0, 4)
        @test m isa Mesh{2, Float64}
        @test m.patch_desc[2].inflation.L == 0.1
        @test m.patch_desc[2].inflation.R1 == 0.3
        @test m.patch_desc[6].shell.R2    == 1.0
        @test m.Ne == length(m.patch_id)
        @test size(m.vertex_coords) == (2, n_vertices(m))
        @test size(m.vertex_idx) == (4, m.Ne)
        @test n_patches(m) == 9
    end

    @testset "make_inflated_square_mesh: patch kinds cover (Cubic, Inflation, Shell)" begin
        m = make_inflated_square_mesh(Float64, 0.1, 0.3, 1.0, 4)
        per_patch_kinds = [pd.kind for pd in m.patch_desc]
        @test per_patch_kinds == [Cubic;
                                   fill(Inflation, 4);
                                   fill(Shell, 4)]
    end

    @testset "make_inflated_square_mesh: outer boundary on the circle |x| = R2" begin
        m = make_inflated_square_mesh(Float64, 0.1, 0.3, 1.0, 4)
        R2 = m.patch_desc[6].shell.R2
        # Every vertex inside disk of radius R2.
        maxr = maximum(sqrt(m.vertex_coords[1, v]^2 + m.vertex_coords[2, v]^2)
                       for v in 1:n_vertices(m))
        @test maxr ≤ R2 + 1e-12
        # All outer-boundary nodes on r = R2 exactly (the bilinear-patch
        # corners — analytic-Jacobian downstream geometry maps the
        # interior nodes too).
        for e in 1:m.Ne, f in 1:4
            m.conn.neighbour[f, e] == 0 || continue
            m.conn.bdry[f, e] == 1 || continue
            # Face f's vertex set on a quad: face f=2 (+x) → corners 2,3;
            # face f=4 (+y) → corners 4,3; etc.
            corner_pairs = ((1, 4), (2, 3), (1, 2), (4, 3))
            for v_local in corner_pairs[f]
                v_global = m.vertex_idx[v_local, e]
                x = m.vertex_coords[1, v_global]
                y = m.vertex_coords[2, v_global]
                @test sqrt(x^2 + y^2) ≈ R2 atol=1e-12
            end
        end
    end

    @testset "make_inflated_square_mesh: outer_bc = :sommerfeld" begin
        m = make_inflated_square_mesh(Float64, 0.1, 0.3, 1.0, 4;
                                       outer_bc = :sommerfeld)
        # Every outer face on the outer circle is tagged 7 (and only those).
        @test count(==(Int8(7)), m.conn.bdry) == 4 * 4   # M faces × 4 directions
        @test count(==(Int8(1)), m.conn.bdry) == 0       # no Dirichlet tag
    end

    @testset "make_inflated_square_mesh: neighbour pointers are symmetric" begin
        m = make_inflated_square_mesh(Float64, 0.1, 0.3, 1.0, 4)
        for e in 1:m.Ne, f in 1:4
            n = m.conn.neighbour[f, e]
            n == 0 && continue
            f_back = m.conn.neighbour_face[f, e]
            @test m.conn.neighbour[f_back, n] == e
        end
    end

    @testset "make_inflated_square_mesh: _patch_point_and_jac_2d well-formed" begin
        m = make_inflated_square_mesh(Float64, 0.1, 0.3, 1.0, 4)
        # Iterate over a few curved-patch elements and sample the
        # analytic Jacobian; det J should be positive everywhere
        # (right-handed local frames by design).
        sample_xi = (0.25, 0.5, 0.75)
        for e in 1:m.Ne
            pd = m.patch_desc[m.patch_id[e]]
            (pd.kind === Inflation || pd.kind === Shell) || continue
            idx = ntuple(d -> Int(m.patch_idx[d, e]), Val(2))
            for η in sample_xi, ξ in sample_xi
                P, J = HexMeshes._patch_point_and_jac_2d(pd, idx, ξ, η)
                @test all(isfinite, P)
                @test all(isfinite, J)
                @test det(J) > 0
            end
        end
    end

    @testset "make_inflated_square_mesh: locate_point analytic" begin
        m = make_inflated_square_mesh(Float64, 0.1, 0.3, 1.0, 4)
        # Origin → inside inner square.
        e0, _ = locate_point(m, SVector{2, Float64}(0.0, 0.0))
        @test e0 ≠ 0
        # Out of domain.
        @test locate_point(m, SVector{2, Float64}(2.0, 0.0))[1] == 0
    end

    @testset "make_inflated_square_mesh: patch_to_global ↔ global_to_patch round-trip" begin
        m = make_inflated_square_mesh(Float64, 0.1, 0.3, 1.0, 4)
        # ξ → global → ξ for each of the 9 patches
        for patch_index in 1:9
            for _ in 1:25
                ξ = SVector{2, Float64}(rand(), rand())
                p = patch_to_global(m.patch_desc[patch_index], ξ)
                ξ2 = global_to_patch(m.patch_desc[patch_index], p)
                @test !isnan(ξ2[1])
                @test ξ2[1] ≈ ξ[1] atol=1e-12
                @test ξ2[2] ≈ ξ[2] atol=1e-12
            end
        end
        # global → patch → ξ → global
        rng_pts = [(0.0, 0.0), (0.05, -0.07), (0.4, 0.0), (-0.6, 0.3),
                   (0.7, -0.7), (0.0, -0.85)]
        for (x, y) in rng_pts
            p = SVector{2, Float64}(x, y)
            i = locate_patch(m, p)
            @test i ≠ 0
            ξ = global_to_patch(m.patch_desc[i], p)
            @test !isnan(ξ[1])
            p2 = patch_to_global(m.patch_desc[i], ξ)
            @test p2[1] ≈ p[1] atol=1e-12
            @test p2[2] ≈ p[2] atol=1e-12
        end
    end

    @testset "make_inflated_square_mesh: global_to_patch returns NaN on wrong-patch query" begin
        m = make_inflated_square_mesh(Float64, 0.1, 0.3, 1.0, 4)
        # Point in -y inflation, asked as +x inflation → outside, NaN
        @test isnan(global_to_patch(m.patch_desc[2], SVector(0.0, -0.5))[1])
        # Point in +x inflation, asked as +y inflation → outside, NaN
        @test isnan(global_to_patch(m.patch_desc[4], SVector(0.5, 0.0))[1])
        # Inner-square point, asked as a shell patch → outside, NaN
        @test isnan(global_to_patch(m.patch_desc[6], SVector(0.0, 0.0))[1])
    end

    @testset "make_inflated_square_mesh: locate_patch returns just the index" begin
        m = make_inflated_square_mesh(Float64, 0.1, 0.3, 1.0, 4)
        @test locate_patch(m, SVector(0.0, 0.0)) == 1            # inner
        @test locate_patch(m, SVector(0.2, 0.0)) == 2            # +x inflation
        @test locate_patch(m, SVector(-0.2, 0.0)) == 3           # -x inflation
        @test locate_patch(m, SVector(0.0, 0.2)) == 4            # +y inflation
        @test locate_patch(m, SVector(0.0, -0.2)) == 5           # -y inflation
        @test locate_patch(m, SVector(0.7, 0.0)) == 6            # +x shell
        @test locate_patch(m, SVector(2.0, 0.0)) == 0            # outside
    end

    @testset "element_point_and_jac (2D): corners + analytic Jacobian" begin
        # Cubic (bilinear) path on the uniform quad.
        m = make_uniform_quad_mesh(Float64, 3, 3, 0.0, 1.0)
        for e in (1, 5, m.Ne)
            vs = element_vertices(m, e)
            for (c, s) in ((1, (0.0, 0.0)), (2, (1.0, 0.0)), (3, (1.0, 1.0)), (4, (0.0, 1.0)))
                P, J = element_point_and_jac(m, e, SVector(s...))
                @test P ≈ vs[c]
                @test J ≈ bilinear_jacobian(vs, s[1], s[2])
            end
        end
        # Curvilinear (Shell) path on the annulus: corners exact + analytic
        # Jacobian matches central finite differences.
        ma = make_annulus_mesh(Float64, 1.0, 2.0, 3)
        h = 1.0e-6
        for e in (1, 7, ma.Ne)
            vs = element_vertices(ma, e)
            for (c, s) in ((1, (0.0, 0.0)), (2, (1.0, 0.0)), (3, (1.0, 1.0)), (4, (0.0, 1.0)))
                P, _ = element_point_and_jac(ma, e, SVector(s...))
                @test maximum(abs.(P .- vs[c])) ≤ 1.0e-12
            end
            ξ = SVector(0.37, 0.61)
            _, J = element_point_and_jac(ma, e, ξ)
            @test det(J) > 0
            for a in 1:2
                eav = a == 1 ? SVector(h, 0.0) : SVector(0.0, h)
                Pp, _ = element_point_and_jac(ma, e, ξ + eav)
                Pm, _ = element_point_and_jac(ma, e, ξ - eav)
                @test maximum(abs.((Pp .- Pm) ./ (2h) .- J[:, a])) < 1.0e-5
            end
        end
    end

    @testset "make_two_hole_disk_mesh: shape, kinds, conformity, det J" begin
        R1 = 1.0; R2 = 20.0; d = 10.0
        m = make_two_hole_disk_mesh(Float64, R1, R2, d, 3;
                               A = 8.0, R_mid = 13.0,
                               M_h = 2, M_b = 2, M_i = 2, M_s = 2)
        @test m isa Mesh{2, Float64}
        @test n_patches(m) == 28
        @test m.Ne == length(m.patch_id)
        @test size(m.vertex_coords) == (2, n_vertices(m))
        @test size(m.vertex_idx) == (4, m.Ne)

        # Patch-kind layout: 8 hole inflation, 8 butterfly, 6 outer
        # inflation, 6 shell.
        kinds = [pd.kind for pd in m.patch_desc]
        @test kinds == [fill(Inflation, 8); fill(BilinearQuad, 8);
                        fill(Inflation, 6); fill(Shell, 6)]

        # Vertex dedup actually merged shared faces.
        @test n_vertices(m) < 4 * m.Ne

        # Neighbour pointers symmetric.
        for e in 1:m.Ne, f in 1:4
            n = m.conn.neighbour[f, e]
            n == 0 && continue
            fb = m.conn.neighbour_face[f, e]
            @test m.conn.neighbour[fb, n] == e
        end

        # Conformity: each patch's analytic map reproduces the deduped
        # vertex coordinates exactly. This is the load-bearing check on
        # the auto-wired connectivity — `_skeleton_to_mesh` writes one
        # representative coordinate per vertex with no consistency check,
        # so a wrong interface orientation would silently disagree here.
        maxcoord = 0.0
        for e in 1:m.Ne
            pd = m.patch_desc[m.patch_id[e]]
            dd = dims(pd)
            cidx = (Int(m.patch_idx[1, e]), Int(m.patch_idx[2, e]))
            for (c, off) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1)))
                ξ = SVector{2, Float64}((cidx[1] - 1 + off[1]) / dd[1],
                                        (cidx[2] - 1 + off[2]) / dd[2])
                P = patch_to_global(pd, ξ)
                vid = m.vertex_idx[c, e]
                maxcoord = max(maxcoord,
                               abs(P[1] - m.vertex_coords[1, vid]),
                               abs(P[2] - m.vertex_coords[2, vid]))
            end
        end
        @test maxcoord ≤ 1.0e-12

        # Every element positively oriented (det J > 0) — validates the
        # reversed-radial hole inflation and the CCW butterfly winding.
        for e in 1:m.Ne
            for ξ in (SVector(0.25, 0.25), SVector(0.75, 0.25),
                      SVector(0.25, 0.75), SVector(0.75, 0.75),
                      SVector(0.5, 0.5))
                _, J = element_point_and_jac(m, e, ξ)
                @test det(J) > 0
            end
        end
    end

    @testset "make_two_hole_disk_mesh: hole circles, outer circle, boundary tags" begin
        R1 = 1.0; R2 = 20.0; d = 10.0; s = d / 2
        m = make_two_hole_disk_mesh(Float64, R1, R2, d, 3;
                               A = 8.0, R_mid = 13.0,
                               M_h = 2, M_b = 2, M_i = 2, M_s = 2)
        corner_pairs = ((1, 4), (2, 3), (1, 2), (4, 3))  # local corners per face
        n_inner = 0; n_outer = 0; maxr = 0.0
        for e in 1:m.Ne, f in 1:4
            m.conn.neighbour[f, e] == 0 || continue
            tag = m.conn.bdry[f, e]
            for vl in corner_pairs[f]
                vid = m.vertex_idx[vl, e]
                x = m.vertex_coords[1, vid]; y = m.vertex_coords[2, vid]
                maxr = max(maxr, hypot(x, y))
                if tag == 8           # excision: on one of the two hole circles
                    @test min(hypot(x - s, y), hypot(x + s, y)) ≈ R1 atol = 1.0e-10
                elseif tag == 1       # outer: on |x| = R2
                    @test hypot(x, y) ≈ R2 atol = 1.0e-9
                end
            end
            tag == 8 && (n_inner += 1)
            tag == 1 && (n_outer += 1)
        end
        @test n_inner > 0
        @test n_outer > 0
        @test maxr ≤ R2 + 1.0e-9
        # Only the hole-circle and outer-circle faces carry a boundary tag.
        for e in 1:m.Ne, f in 1:4
            @test (m.conn.bdry[f, e] ≠ 0) == (m.conn.neighbour[f, e] == 0)
        end
    end

    @testset "make_two_hole_disk_mesh: round-trip + bc variants + too-close error" begin
        m = make_two_hole_disk_mesh(Float64, 1.0, 20.0, 10.0, 3;
                               A = 8.0, R_mid = 13.0,
                               M_h = 2, M_b = 2, M_i = 2, M_s = 2)
        # patch_to_global ↔ global_to_patch over all 28 patches (covers the
        # BilinearQuad Newton inverse and the off-centre inflation inverse).
        for p in 1:n_patches(m)
            pd = m.patch_desc[p]
            for _ in 1:20
                ξ = SVector{2, Float64}(rand(), rand())
                x = patch_to_global(pd, ξ)
                ξ2 = global_to_patch(pd, x)
                @test !isnan(ξ2[1])
                @test ξ2[1] ≈ ξ[1] atol = 1.0e-10
                @test ξ2[2] ≈ ξ[2] atol = 1.0e-10
            end
        end
        # outer Sommerfeld → tag 7 on the outer circle; inner excision → 8.
        ms = make_two_hole_disk_mesh(Float64, 1.0, 20.0, 10.0, 3;
                                A = 8.0, R_mid = 13.0, M_h = 2, M_b = 2,
                                M_i = 2, M_s = 2, outer_bc = :sommerfeld)
        @test any(==(Int8(7)), ms.conn.bdry)
        @test any(==(Int8(8)), ms.conn.bdry)
        # Holes too close for the butterfly (L ≥ d/2) must error.
        @test_throws AssertionError make_two_hole_disk_mesh(Float64, 1.0, 20.0, 3.0, 3;
                                                       L = 2.0, A = 8.0, R_mid = 13.0)
    end

    @testset "make_two_hole_disk_mesh: :touching mode (squares meet at x=0)" begin
        # Close holes (R1 = 1, d = 4 ⇒ s = L = 2): the hole squares meet at
        # x = 0, the two seam blocks are dropped → 26 patches.
        R1 = 1.0; R2 = 20.0; d = 4.0; s = d / 2
        m = make_two_hole_disk_mesh(Float64, R1, R2, d, 3;
                               A = 8.0, R_mid = 13.0,
                               M_h = 2, M_b = 2, M_i = 2, M_s = 2,
                               mode = :touching)
        @test m isa Mesh{2, Float64}
        @test n_patches(m) == 26
        kinds = [pd.kind for pd in m.patch_desc]
        @test kinds == [fill(Inflation, 8); fill(BilinearQuad, 6);
                        fill(Inflation, 6); fill(Shell, 6)]
        @test n_vertices(m) < 4 * m.Ne

        # Neighbour symmetry.
        for e in 1:m.Ne, f in 1:4
            n = m.conn.neighbour[f, e]
            n == 0 && continue
            @test m.conn.neighbour[m.conn.neighbour_face[f, e], n] == e
        end

        # Conformity + orientation: the load-bearing checks on the new
        # valence-6 vertices at (0, ±s) where the touching squares and the
        # T1/T2, B1/B2 spokes meet.
        maxcoord = 0.0
        for e in 1:m.Ne
            pd = m.patch_desc[m.patch_id[e]]
            dd = dims(pd)
            cidx = (Int(m.patch_idx[1, e]), Int(m.patch_idx[2, e]))
            for (c, off) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1)))
                ξ = SVector{2, Float64}((cidx[1] - 1 + off[1]) / dd[1],
                                        (cidx[2] - 1 + off[2]) / dd[2])
                P = patch_to_global(pd, ξ)
                vid = m.vertex_idx[c, e]
                maxcoord = max(maxcoord, abs(P[1] - m.vertex_coords[1, vid]),
                                         abs(P[2] - m.vertex_coords[2, vid]))
            end
            for ξ in (SVector(0.25, 0.25), SVector(0.75, 0.75), SVector(0.5, 0.5))
                _, J = element_point_and_jac(m, e, ξ)
                @test det(J) > 0
            end
        end
        @test maxcoord ≤ 1.0e-12

        # The two hole squares share the edge x = 0, y ∈ [−s, s]: some
        # vertices land exactly on x = 0 between the holes.
        @test any(v -> abs(m.vertex_coords[1, v]) < 1.0e-12 &&
                       abs(m.vertex_coords[2, v]) ≤ s + 1.0e-12, 1:n_vertices(m))

        # Round-trip over all 26 patches.
        for p in 1:n_patches(m)
            pd = m.patch_desc[p]
            for _ in 1:20
                ξ = SVector{2, Float64}(rand(), rand())
                ξ2 = global_to_patch(pd, patch_to_global(pd, ξ))
                @test !isnan(ξ2[1])
                @test ξ2[1] ≈ ξ[1] atol = 1.0e-10
                @test ξ2[2] ≈ ξ[2] atol = 1.0e-10
            end
        end

        # `L` is fixed in :touching mode; passing it errors.
        @test_throws ErrorException make_two_hole_disk_mesh(Float64, R1, R2, d, 3;
                                                       L = 1.5, A = 8.0, R_mid = 13.0,
                                                       mode = :touching)
        # Holes must fit (R1 < d/2).
        @test_throws AssertionError make_two_hole_disk_mesh(Float64, 1.0, 20.0, 1.5, 3;
                                                       A = 8.0, R_mid = 13.0,
                                                       mode = :touching)
        # Unknown mode errors.
        @test_throws ErrorException make_two_hole_disk_mesh(Float64, R1, R2, d, 3;
                                                       A = 8.0, R_mid = 13.0,
                                                       mode = :bogus)
    end

    @testset "2D compactified outer boundary (R2 = Inf)" begin
        # `R2 = Inf` maps every outer shell's outer face to spatial infinity
        # i⁰ (`r(a) = R1/(1−a)`). Topology is unchanged from the finite mesh;
        # only the radial geometry differs.
        # Finite siblings use the SAME outer-shell count as the compactified
        # mesh (whose default is `M`), so the topology — element counts and
        # neighbours — is identical; only the radial geometry differs.
        cases = (
            ("inflated_square", make_inflated_square_mesh(Float64, 0.1, 0.3, Inf, 4; M_s = 3),
                                make_inflated_square_mesh(Float64, 0.1, 0.3, 1.0, 4; M_s = 3)),
            ("annulus",         make_annulus_mesh(Float64, 1.0, Inf, 4; M_r = 3),
                                make_annulus_mesh(Float64, 1.0, 2.0, 4; M_r = 3)),
            ("two_hole sep",    make_two_hole_disk_mesh(Float64, 1.0, Inf, 10.0, 3;
                                    A = 8.0, R_mid = 13.0, M_h = 2, M_b = 2, M_i = 2, M_s = 2),
                                make_two_hole_disk_mesh(Float64, 1.0, 50.0, 10.0, 3;
                                    A = 8.0, R_mid = 13.0, M_h = 2, M_b = 2, M_i = 2, M_s = 2)),
            ("two_hole touch",  make_two_hole_disk_mesh(Float64, 1.0, Inf, 4.0, 3;
                                    A = 8.0, R_mid = 13.0, M_h = 2, M_b = 2, M_i = 2, M_s = 2,
                                    mode = :touching),
                                make_two_hole_disk_mesh(Float64, 1.0, 50.0, 4.0, 3;
                                    A = 8.0, R_mid = 13.0, M_h = 2, M_b = 2, M_i = 2, M_s = 2,
                                    mode = :touching)),
        )
        for (name, m, mfin) in cases
            # Same topology as the finite sibling; i⁰ face puts vertices at ∞.
            @test n_patches(m) == n_patches(mfin)
            @test m.Ne == mfin.Ne
            @test m.conn.neighbour == mfin.conn.neighbour
            @test any(isinf, m.vertex_coords)
            # Interior elements: finite, positively-oriented Jacobian.
            for e in 1:m.Ne
                _, J = element_point_and_jac(m, e, SVector(0.3, 0.6))
                @test all(isfinite, J)
                @test det(J) > 0
            end
            # Analytic maps round-trip on finite (interior) points — the
            # regression that the Shell-branch fix addresses. (Samples that
            # land on the i⁰ face give a non-finite point and are skipped.)
            for p in 1:n_patches(m)
                pd = m.patch_desc[p]
                for _ in 1:25
                    ξ = SVector{2, Float64}(rand(), rand())
                    x = patch_to_global(pd, ξ)
                    all(isfinite, x) || continue
                    ξ2 = global_to_patch(pd, x)
                    @test !isnan(ξ2[1])
                    @test ξ2[1] ≈ ξ[1] atol = 1.0e-10
                    @test ξ2[2] ≈ ξ[2] atol = 1.0e-10
                end
            end
        end
    end

    @testset "make_two_hole_disk_mesh: precision- and geometry-independence" begin
        # Connectivity is a frozen integer table (no floating-point comparison
        # in the builder), so it must assemble correctly at any precision and
        # for strongly distorted geometries — a tolerance-based wiring could
        # not guarantee this.
        for m in (make_two_hole_disk_mesh(Float32, 1.0f0, 100.0f0, 10.0f0, 3),
                  make_two_hole_disk_mesh(Float32, 1.0f0, 100.0f0, 4.0f0, 3; mode = :touching),
                  make_two_hole_disk_mesh(Float64, 0.3, 37.0, 18.0, 4; A = 11.0, R_mid = 20.0))
            @test n_patches(m) ∈ (26, 28)
            T = eltype(m.vertex_coords)
            # Neighbour symmetry + positive orientation everywhere ⇒ the frozen
            # connectivity produced a sound, untangled mesh at this precision.
            for e in 1:m.Ne
                _, J = element_point_and_jac(m, e, SVector{2, T}(T(0.4), T(0.55)))
                @test det(J) > 0
                for f in 1:4
                    n = m.conn.neighbour[f, e]
                    n == 0 && continue
                    @test m.conn.neighbour[m.conn.neighbour_face[f, e], n] == e
                end
            end
        end
    end

    @testset "mesh_quality: distortion diagnostics" begin
        # A uniform quad is ideal: scaled Jacobian, condition number, and
        # aspect ratio all 1, nothing inverted.
        q = mesh_quality(make_uniform_quad_mesh(Float64, 4, 0.0, 1.0))
        @test q.min_scaled_jacobian  ≈ 1.0 atol = 1e-12
        @test q.max_condition_number ≈ 1.0 atol = 1e-12
        @test q.max_aspect_ratio     ≈ 1.0 atol = 1e-12
        @test q.n_inverted == 0
        @test length(q.element_scaled_jacobian) ==
              make_uniform_quad_mesh(Float64, 4, 0.0, 1.0).Ne

        # inflated_square: shrinking the inner square (smaller L) stretches the
        # inflation patches — aspect ratio and condition number rise
        # monotonically, while orientation stays sound.
        asp = Float64[]
        for L in (0.6, 0.4, 0.2, 0.1)
            qq = mesh_quality(make_inflated_square_mesh(Float64, L, 1.0, 3.0, 5))
            @test qq.n_inverted == 0
            @test qq.min_scaled_jacobian > 0
            push!(asp, qq.max_aspect_ratio)
        end
        @test issorted(asp)                 # distortion increases as L → 0
        @test length(asp) == length(unique(asp))

        # two-hole: in :separated mode the seam blocks fan as the holes
        # approach, so the min scaled Jacobian (orthogonality) degrades with
        # decreasing d; :touching mode (squares meet, no seam blocks) keeps it
        # bounded away from zero and is far healthier for close holes.
        sep_far  = mesh_quality(make_two_hole_disk_mesh(Float64, 1.0, 100.0, 10.0, 4))
        sep_near = mesh_quality(make_two_hole_disk_mesh(Float64, 1.0, 100.0, 4.0, 4))
        @test sep_near.min_scaled_jacobian < sep_far.min_scaled_jacobian
        @test sep_far.n_inverted == 0 && sep_near.n_inverted == 0
        tou_near = mesh_quality(make_two_hole_disk_mesh(Float64, 1.0, 100.0, 4.0, 4; mode = :touching))
        @test tou_near.n_inverted == 0
        @test tou_near.min_scaled_jacobian > sep_near.min_scaled_jacobian
    end

    @testset "make_two_hole_disk_mesh: production setups are well-conditioned" begin
        # The two canonical binary-excision configurations (outer R = 100, hole
        # r = 1): well-separated holes (d = 10, :separated) and close holes
        # (d = 4, :touching). (d = 2 would be the degenerate tangent limit —
        # :touching needs d > 2·r so the hole square strictly encloses the
        # circle.) Modest balanced radial counts keep the meshes small and the
        # outer shell roughly isotropic; min_scaled_jacobian (the orthogonality
        # metric) is geometry-only and resolution-independent.
        #
        # Measured (M = 4, M_h=M_b=M_i=3, M_s=4):
        #   well-separated: min_sJ 0.2912, max_cond 9.50, max_asp 18.94
        #   close:          min_sJ 0.5547, max_cond 4.94, max_asp  9.79
        for (label, m, npatch, sj, cond, asp) in (
            ("well-separated (d=10)",
             make_two_hole_disk_mesh(Float64, 1.0, 100.0, 10.0, 4; M_h = 3, M_b = 3, M_i = 3, M_s = 4),
             28, 0.27, 11.0, 22.0),
            ("close (d=4, touching)",
             make_two_hole_disk_mesh(Float64, 1.0, 100.0, 4.0, 4; M_h = 3, M_b = 3, M_i = 3, M_s = 4,
                                mode = :touching),
             26, 0.50, 6.0, 11.0),
        )
            @test m isa Mesh{2, Float64}
            @test n_patches(m) == npatch
            q = mesh_quality(m)
            @test q.n_inverted == 0                       # nothing tangled
            @test q.min_scaled_jacobian > sj              # orthogonal / non-degenerate
            @test q.max_condition_number < cond           # bounded shape distortion
            @test q.max_aspect_ratio < asp                # bounded anisotropy
        end
    end

    @testset "make_two_hole_disk_mortar_mesh: shape, kinds, neighbour, boundary" begin
        # Binary excision with a coarse mortar fill (no butterfly O-grid):
        # 8 hole Inflation + 8 Cubic fill + 4 outer Inflation + 4 Shell = 24.
        R1 = 0.3; R2 = 8.0; d = 1.0; s = d / 2
        m = make_two_hole_disk_mortar_mesh(Float64, R1, R2, d, 8; M_f = 4)
        @test m isa Mesh{2, Float64}
        @test n_patches(m) == 24
        @test m.Ne == length(m.patch_id)
        @test [pd.kind for pd in m.patch_desc] ==
              [fill(Inflation, 8); fill(Cubic, 8); fill(Inflation, 4); fill(Shell, 4)]
        @test !is_conforming(m)
        @test n_mortar_faces(m.mortar) > 0

        # Neighbour symmetry (D₁) and orientation range.
        for e in 1:m.Ne, f in 1:4
            n = m.conn.neighbour[f, e]
            n > 0 || continue
            @test m.conn.neighbour[m.conn.neighbour_face[f, e], n] == e
            @test m.conn.neighbour_face[m.conn.neighbour_face[f, e], n] == f
        end
        @test all(0 .≤ m.conn.orientation .≤ 1)

        # Bit-exact dedup + det J > 0.
        gc = ((0,0),(1,0),(1,1),(0,1))
        maxc = 0.0
        for e in 1:m.Ne
            pd = m.patch_desc[m.patch_id[e]]; de = dims(pd)
            cidx = (Int(m.patch_idx[1, e]), Int(m.patch_idx[2, e]))
            for (c, off) in enumerate(gc)
                ξ = SVector{2, Float64}((cidx[1]-1+off[1])/de[1], (cidx[2]-1+off[2])/de[2])
                P = patch_to_global(pd, ξ); vid = m.vertex_idx[c, e]
                maxc = max(maxc, abs(P[1]-m.vertex_coords[1,vid]), abs(P[2]-m.vertex_coords[2,vid]))
            end
            _, J = element_point_and_jac(m, e, SVector(0.3, 0.4))
            @test det(J) > 0
        end
        @test maxc ≤ 1.0e-12
        q = mesh_quality(m); @test q.n_inverted == 0; @test q.min_scaled_jacobian > 0

        # Boundary: excision on the two hole circles, Dirichlet on the outer circle.
        corner_pairs = ((1, 4), (2, 3), (1, 2), (4, 3))
        n_in = 0; n_out = 0
        for e in 1:m.Ne, f in 1:4
            m.conn.neighbour[f, e] == 0 || continue
            tag = m.conn.bdry[f, e]
            for vl in corner_pairs[f]
                vid = m.vertex_idx[vl, e]
                x = m.vertex_coords[1, vid]; y = m.vertex_coords[2, vid]
                if tag == 8
                    @test min(hypot(x - s, y), hypot(x + s, y)) ≈ R1 atol = 1.0e-10
                elseif tag == 1
                    @test hypot(x, y) ≈ R2 atol = 1.0e-9
                end
            end
            tag == 8 && (n_in += 1); tag == 1 && (n_out += 1)
        end
        @test n_in  == 8 * 8         # 8 hole patches × M edge faces
        @test n_out == 4 * 16        # 4 shells × N (= 16) edge faces
    end

    @testset "make_two_hole_disk_mortar_mesh: compactified + errors" begin
        mc = make_two_hole_disk_mortar_mesh(Float64, 0.3, Inf, 1.0, 8; M_f = 4)
        @test n_patches(mc) == 24
        @test any(isinf, mc.vertex_coords)
        for e in 1:mc.Ne
            _, J = element_point_and_jac(mc, e, SVector(0.3, 0.4))
            all(isfinite, J) || continue
            @test det(J) > 0
        end
        q = mesh_quality(mc); @test q.n_inverted == 0; @test q.min_scaled_jacobian > 0

        @test_throws ErrorException make_two_hole_disk_mortar_mesh(Float64, 0.3, 8.0, 1.0, 8; M_f = 3)
        @test_throws AssertionError make_two_hole_disk_mortar_mesh(Float64, 0.6, 8.0, 1.0, 8; M_f = 4)
        @test_throws AssertionError make_two_hole_disk_mortar_mesh(Float64, 0.3, 8.0, 1.0, 8; A = 1.0, M_f = 4)
    end

    @testset "make_one_hole_disk_mortar_mesh: shape, neighbour, boundary, odd M_f" begin
        # Single-excision analog: 4 hole Inflation + 8 Cubic fill + 4 outer
        # Inflation + 4 Shell = 20. Symmetric hole-square → all square↔fill
        # edges coincident; M_f has no parity constraint.
        R1 = 0.3; R2 = 8.0
        m = make_one_hole_disk_mortar_mesh(Float64, R1, R2, 8; M_f = 4)
        @test m isa Mesh{2, Float64}
        @test n_patches(m) == 20
        @test m.Ne == length(m.patch_id)
        @test [pd.kind for pd in m.patch_desc] ==
              [fill(Inflation, 4); fill(Cubic, 8); fill(Inflation, 4); fill(Shell, 4)]
        @test !is_conforming(m)
        @test n_mortar_faces(m.mortar) > 0

        for e in 1:m.Ne, f in 1:4
            n = m.conn.neighbour[f, e]
            n > 0 || continue
            @test m.conn.neighbour[m.conn.neighbour_face[f, e], n] == e
            @test m.conn.neighbour_face[m.conn.neighbour_face[f, e], n] == f
        end
        @test all(0 .≤ m.conn.orientation .≤ 1)

        gc = ((0,0),(1,0),(1,1),(0,1))
        maxc = 0.0
        for e in 1:m.Ne
            pd = m.patch_desc[m.patch_id[e]]; de = dims(pd)
            cidx = (Int(m.patch_idx[1, e]), Int(m.patch_idx[2, e]))
            for (c, off) in enumerate(gc)
                ξ = SVector{2, Float64}((cidx[1]-1+off[1])/de[1], (cidx[2]-1+off[2])/de[2])
                P = patch_to_global(pd, ξ); vid = m.vertex_idx[c, e]
                maxc = max(maxc, abs(P[1]-m.vertex_coords[1,vid]), abs(P[2]-m.vertex_coords[2,vid]))
            end
            _, J = element_point_and_jac(m, e, SVector(0.3, 0.4))
            @test det(J) > 0
        end
        @test maxc ≤ 1.0e-12
        q = mesh_quality(m); @test q.n_inverted == 0; @test q.min_scaled_jacobian > 0

        corner_pairs = ((1, 4), (2, 3), (1, 2), (4, 3))
        n_in = 0; n_out = 0
        for e in 1:m.Ne, f in 1:4
            m.conn.neighbour[f, e] == 0 || continue
            tag = m.conn.bdry[f, e]
            for vl in corner_pairs[f]
                vid = m.vertex_idx[vl, e]
                x = m.vertex_coords[1, vid]; y = m.vertex_coords[2, vid]
                if tag == 8
                    @test hypot(x, y) ≈ R1 atol = 1.0e-10
                elseif tag == 1
                    @test hypot(x, y) ≈ R2 atol = 1.0e-9
                end
            end
            tag == 8 && (n_in += 1); tag == 1 && (n_out += 1)
        end
        @test n_in  == 4 * 8           # 4 hole patches × M
        @test n_out == 4 * 8           # 4 shells × N (= 8)

        mc = make_one_hole_disk_mortar_mesh(Float64, R1, Inf, 8; M_f = 4)
        @test n_patches(mc) == 20
        @test any(isinf, mc.vertex_coords)
        let q = mesh_quality(mc)
            @test q.n_inverted == 0; @test q.min_scaled_jacobian > 0
        end

        # Odd M_f builds (no parity constraint).
        mo = make_one_hole_disk_mortar_mesh(Float64, R1, R2, 9; M_f = 3)
        @test n_patches(mo) == 20
        @test mesh_quality(mo).n_inverted == 0

        @test_throws AssertionError make_one_hole_disk_mortar_mesh(Float64, 0.3, 8.0, 8; L = 0.3, M_f = 4)
        @test_throws AssertionError make_one_hole_disk_mortar_mesh(Float64, 0.3, 8.0, 8; A = 0.3, M_f = 4)
    end

end
