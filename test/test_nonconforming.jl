# Tests for non-conforming block interfaces: arbitrary p:q patch faces
# with hanging nodes and a mortar overlap table. Covers the pure overlap
# topology (`_face_overlaps`, `_orient_axes`, `_match_neighbour_vertex`)
# and the end-to-end reference builders (`make_nonconforming_quad_mesh`,
# `make_nonconforming_hex_mesh`).

using HexMeshes
using HexMeshes: Mesh, PatchDesc, PatchCubic, PatchShell, FaceLink, SkeletonMesh,
                 boundary_link, interior_link, nonconforming_link,
                 _skeleton_to_mesh, _face_overlaps, _axis_overlaps,
                 _face_overlaps_sub, _match_neighbour_vertex_sub,
                 _orient_axes, _match_neighbour_vertex, _neigh_tangent_cell,
                 _neigh_tangent_vertex, _link_is_conforming,
                 n_vertices, n_mortar_faces, is_conforming, mortar_segments
using Test

# ---- Exact-rational helpers over a MortarSegment ----------------------
_seg_rect_a(s) = ntuple(t -> (s.a_lo[t] // s.den_a[t], s.a_hi[t] // s.den_a[t]),
                        length(s.den_a))
_seg_rect_b(s) = ntuple(t -> (s.b_lo[t] // s.den_b[t], s.b_hi[t] // s.den_b[t]),
                        length(s.den_b))
_seg_area_a(s) = prod((s.a_hi[t] - s.a_lo[t]) // s.den_a[t]
                      for t in 1:length(s.den_a))
_seg_in_unit(s) = all(0 <= s.a_lo[t] <= s.a_hi[t] <= s.den_a[t] &&
                      0 <= s.b_lo[t] <= s.b_hi[t] <= s.den_b[t]
                      for t in 1:length(s.den_a))

# Full invariant battery on a built non-conforming mesh.
function check_nonconforming_invariants(m::Mesh{D}) where {D}
    nf = 2 * D

    # (a) Every non-conforming face's segments exactly tile its [0,1]^(D-1):
    #     areas sum to 1, each rect lies in the unit cube, neighbour
    #     element-faces are distinct, and bdry/neighbour states are
    #     mutually exclusive and exhaustive.
    for e in 1:m.Ne, f in 1:nf
        nb = m.conn.neighbour[f, e]
        bd = m.conn.bdry[f, e]
        # exactly one of: interior (>0), boundary (==0 & bd≠0), mortar (<0)
        @test (nb > 0) + (nb == 0 && bd != 0) + (nb < 0) == 1
        nb < 0 || continue
        segs = mortar_segments(m, f, e)
        @test !isempty(segs)
        @test all(_seg_in_unit, segs)
        @test sum(_seg_area_a, segs) == 1            # exact rational tiling
        nbrs = [(Int(s.nbr_elem), Int(s.nbr_face)) for s in segs]
        @test length(unique(nbrs)) == length(nbrs)   # no double cover
    end

    # (b) Overlap symmetry: A→B segment ⇒ matching B→A segment with the
    #     two parametric rectangles swapped.
    for e in 1:m.Ne, f in 1:nf
        m.conn.neighbour[f, e] < 0 || continue
        for s in mortar_segments(m, f, e)
            back = mortar_segments(m, Int(s.nbr_face), Int(s.nbr_elem))
            @test any(b -> Int(b.nbr_elem) == e && Int(b.nbr_face) == f &&
                           _seg_rect_b(b) == _seg_rect_a(s) &&
                           _seg_rect_a(b) == _seg_rect_b(s), back)
        end
    end

    # (c) Vertex bookkeeping: every id 1..n_vertices is referenced, and no two
    #     distinct ids share a physical location (dedup neither missed a
    #     merge nor invented a duplicate).
    @test Set(vec(m.vertex_idx)) == Set(1:n_vertices(m))
    coords = [Tuple(m.vertex_coords[:, v]) for v in 1:n_vertices(m)]
    @test length(unique(coords)) == n_vertices(m)

    # (d) Geometry: no inverted/degenerate elements.
    q = mesh_quality(m)
    @test q.n_inverted == 0
    @test q.min_scaled_jacobian > 0
    return q
end

@testset "non-conforming interfaces" begin

    # ---- Pure overlap topology -------------------------------------
    @testset "overlap topology (pure)" begin
        # Per-axis overlaps tile both partitions exactly.
        for MtA in 1:6, MtB in 1:6
            ov = _axis_overlaps(MtA, MtB)
            for ac in 1:MtA
                segs = sort([(o[3], o[4]) for o in ov if o[1] == ac])
                @test segs[1][1] == 0 && segs[end][2] == MtB
                @test all(segs[k][2] == segs[k + 1][1] for k in 1:length(segs) - 1)
            end
            for bc in 1:MtB
                segs = sort([(o[5], o[6]) for o in ov if o[2] == bc])
                @test segs[1][1] == 0 && segs[end][2] == MtA
                @test all(segs[k][2] == segs[k + 1][1] for k in 1:length(segs) - 1)
            end
        end

        # Equal resolution reproduces the conforming neighbour map and
        # vertex map for every orientation (D=2 and D=3).
        for o in 0:1, Mt in (1, 2, 5)
            for k in 0:Mt
                @test _match_neighbour_vertex((k,), (Mt,), (Mt,), o) ==
                      _neigh_tangent_vertex(o, (k,), (Mt,))
            end
            for ov in _face_overlaps((Mt,), (Mt,), o)
                @test ov.a_lo == (0,) && ov.a_hi == ov.den_a
                @test ov.b_cell == _neigh_tangent_cell(o, ov.a_cell, (Mt,))
            end
        end
        for o in 0:7, Mt1 in (1, 2, 3), Mt2 in (1, 2, 3)
            perm, _ = _orient_axes(o, Val(2))
            Mt_A = (Mt1, Mt2)
            Mt_B = (Mt_A[findfirst(==(1), perm)], Mt_A[findfirst(==(2), perm)])
            for k1 in 0:Mt1, k2 in 0:Mt2
                @test _match_neighbour_vertex((k1, k2), Mt_A, Mt_B, o) ==
                      _neigh_tangent_vertex(o, (k1, k2), Mt_A)
            end
            for ov in _face_overlaps(Mt_A, Mt_B, o)
                @test ov.a_lo == (0, 0) && ov.a_hi == ov.den_a
                @test ov.b_cell == _neigh_tangent_cell(o, ov.a_cell, Mt_A)
            end
        end
    end

    # ---- 2D reference builder --------------------------------------
    @testset "make_nonconforming_quad_mesh" begin
        # Conforming degenerate case (equal resolution).
        mc = make_nonconforming_quad_mesh(Float64, 2, 3, 3)
        @test is_conforming(mc)
        @test n_mortar_faces(mc.mortar) == 0
        @test !any(<(0), mc.conn.neighbour)
        check_nonconforming_invariants(mc)

        # Genuinely non-conforming, various ratios (incl. coprime).
        for (Mx, MyL, MyR) in ((1, 2, 3), (1, 1, 2), (2, 4, 6), (1, 3, 5), (2, 3, 7))
            m = make_nonconforming_quad_mesh(Float64, Mx, MyL, MyR)
            @test !is_conforming(m)
            @test m.Ne == Mx * MyL + Mx * MyR
            g = gcd(MyL, MyR)
            @test n_vertices(m) == (Mx + 1) * (MyL + 1) + (Mx + 1) * (MyR + 1) - (g + 1)
            # non-conforming faces = element-faces on each side of the seam
            @test n_mortar_faces(m.mortar) == MyL + MyR
            q = check_nonconforming_invariants(m)
            @test q.min_scaled_jacobian == 1.0   # axis-aligned boxes
        end
    end

    # ---- 3D reference builder --------------------------------------
    @testset "make_nonconforming_hex_mesh" begin
        mc = make_nonconforming_hex_mesh(Float64, 2, 2, 2)
        @test is_conforming(mc)
        check_nonconforming_invariants(mc)

        for (Mx, ML, MR) in ((1, 2, 3), (1, 1, 2), (1, 2, 4), (1, 3, 5))
            m = make_nonconforming_hex_mesh(Float64, Mx, ML, MR)
            @test !is_conforming(m)
            @test m.Ne == Mx * ML^2 + Mx * MR^2
            @test n_mortar_faces(m.mortar) == ML^2 + MR^2
            # corner dedup: shared face coincidences = (g+1)^2 grid points
            g = gcd(ML, MR)
            @test n_vertices(m) == (Mx + 1) * (ML + 1)^2 + (Mx + 1) * (MR + 1)^2 - (g + 1)^2
            q = check_nonconforming_invariants(m)
            @test q.min_scaled_jacobian == 1.0
        end
    end

    # ---- 3D shared-edge unification (valence ≥ 3) ------------------
    # Patches meeting only along an edge (sharing no face) must still
    # have their coincident hanging-edge nodes deduplicated. The
    # `no-duplicate-coordinate` invariant in the checker is the key test.
    @testset "3D shared-edge junctions" begin
        cub(dx, x0, x1) = PatchDesc(PatchCubic{3, Float64}(dx, x0, x1))

        # Valence-3: A (coarse) shares non-conforming faces with B and C;
        # B and C meet only along the edge (x=1, z=1).
        A = cub((1, 2, 1), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        B = cub((1, 3, 1), (1.0, 0.0, 0.0), (2.0, 1.0, 1.0))
        C = cub((1, 3, 1), (0.0, 0.0, 1.0), (1.0, 1.0, 2.0))
        f3 = Matrix{Vector{FaceLink}}(undef, 6, 3)
        for q in 1:3, f in 1:6; f3[f, q] = boundary_link(f); end
        f3[2, 1] = nonconforming_link(2, 1, 0)   # A+x ↔ B−x
        f3[6, 1] = nonconforming_link(3, 5, 0)   # A+z ↔ C−z
        f3[1, 2] = nonconforming_link(1, 2, 0)
        f3[5, 3] = nonconforming_link(1, 6, 0)
        m3 = _skeleton_to_mesh(SkeletonMesh{3, Float64}([A, B, C], f3))
        @test !is_conforming(m3)
        check_nonconforming_invariants(m3)

        # Valence-4: four patches around the edge (x=1, z=1) at distinct
        # resolutions (2,3,3,4). The diagonal pair A,D meet only at the
        # edge and share the fraction 1/2 (= 2/4) hanging node.
        A4 = cub((1, 2, 1), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        B4 = cub((1, 3, 1), (1.0, 0.0, 0.0), (2.0, 1.0, 1.0))
        C4 = cub((1, 3, 1), (0.0, 0.0, 1.0), (1.0, 1.0, 2.0))
        D4 = cub((1, 4, 1), (1.0, 0.0, 1.0), (2.0, 1.0, 2.0))
        f4 = Matrix{Vector{FaceLink}}(undef, 6, 4)
        for q in 1:4, f in 1:6; f4[f, q] = boundary_link(f); end
        f4[2, 1] = nonconforming_link(2, 1, 0)   # A+x ↔ B−x
        f4[1, 2] = nonconforming_link(1, 2, 0)
        f4[6, 1] = nonconforming_link(3, 5, 0)   # A+z ↔ C−z
        f4[5, 3] = nonconforming_link(1, 6, 0)
        f4[6, 2] = nonconforming_link(4, 5, 0)   # B+z ↔ D−z
        f4[5, 4] = nonconforming_link(2, 6, 0)
        f4[2, 3] = nonconforming_link(4, 1, 0)   # C+x ↔ D−x
        f4[1, 4] = nonconforming_link(3, 2, 0)
        m4 = _skeleton_to_mesh(SkeletonMesh{3, Float64}([A4, B4, C4, D4], f4))
        @test !is_conforming(m4)
        check_nonconforming_invariants(m4)
        # The shared fraction-1/2 node of A and D is deduplicated: the
        # physical point (1, 1/2, 1) occurs exactly once.
        @test count(v -> Tuple(m4.vertex_coords[:, v]) == (1.0, 0.5, 1.0),
                    1:n_vertices(m4)) == 1
    end

    # ---- Curved interface ------------------------------------------
    # Two 2D shell sectors stacked radially, sharing the circle r=2 at
    # different angular resolutions. The integer/rational dedup is
    # coordinate-agnostic, so curved corners coincide exactly and hanging
    # nodes lie on the shared arc. (The O(h²) coarse-chord vs fine-arc gap
    # is a solver/mortar concern, deferred.)
    @testset "curved (shell) interface" begin
        inner = PatchDesc(PatchShell{2, Float64}((2, 3), Int8(1),
                          0.0, 1.0, -1.0, 1.0, 0.0, 0.0, 1.0, 2.0))
        outer = PatchDesc(PatchShell{2, Float64}((2, 5), Int8(1),
                          0.0, 1.0, -1.0, 1.0, 0.0, 0.0, 2.0, 3.0))
        faces = Matrix{Vector{FaceLink}}(undef, 4, 2)
        for q in 1:2, f in 1:4; faces[f, q] = boundary_link(f); end
        faces[2, 1] = nonconforming_link(2, 1, 0)
        faces[1, 2] = nonconforming_link(1, 2, 0)
        m = _skeleton_to_mesh(SkeletonMesh{2, Float64}([inner, outer], faces))
        @test !is_conforming(m)
        check_nonconforming_invariants(m)
        # Hanging nodes lie on the shared circle r = 2; corners dedup to a
        # single shared vertex each (inner 4 + outer 6 − 2 = 8 on the arc).
        on_arc = count(v -> isapprox(hypot(m.vertex_coords[:, v]...), 2.0;
                                     atol = 1e-9), 1:n_vertices(m))
        @test on_arc == 8
    end

    # ---- Sub-rect overlap math reduces to the full-face case -------
    @testset "sub-rect reduction (full rect ≡ plain)" begin
        norm_ovs(ovs) = sort([(ov.a_cell, ov.b_cell,
            ntuple(t -> (ov.a_lo[t] // ov.den_a[t], ov.a_hi[t] // ov.den_a[t]),
                   length(ov.den_a)),
            ntuple(t -> (ov.b_lo[t] // ov.den_b[t], ov.b_hi[t] // ov.den_b[t]),
                   length(ov.den_b))) for ov in ovs])
        full = NTuple{3, Int}[]
        for o in 0:1, MtA in 1:4, MtB in 1:4
            @test norm_ovs(_face_overlaps_sub((MtA,), (MtB,), o, full, full)) ==
                  norm_ovs(_face_overlaps((MtA,), (MtB,), o))
            for k in 0:MtA
                @test _match_neighbour_vertex_sub((k,), (MtA,), (MtB,), o, full, full) ==
                      _match_neighbour_vertex((k,), (MtA,), (MtB,), o)
            end
        end
        for o in 0:7, MtA1 in 1:3, MtA2 in 1:3, MtB1 in 1:3, MtB2 in 1:3
            Mt_A = (MtA1, MtA2); Mt_B = (MtB1, MtB2)
            @test norm_ovs(_face_overlaps_sub(Mt_A, Mt_B, o, full, full)) ==
                  norm_ovs(_face_overlaps(Mt_A, Mt_B, o))
        end
    end

    # ---- 2D coarse face split among several finer blocks -----------
    @testset "make_split_quad_mesh" begin
        for (MxA, MyA, Mr, MyB, MyC) in ((1, 2, 1, 2, 3), (2, 3, 2, 4, 5),
                                         (1, 4, 1, 2, 2), (1, 1, 1, 3, 2))
            m = make_split_quad_mesh(Float64, MxA, MyA, Mr, MyB, MyC)
            @test !is_conforming(m)
            @test m.Ne == MxA * MyA + Mr * MyB + Mr * MyC
            # every element-face on the split seam (both sides) is a mortar
            @test n_mortar_faces(m.mortar) == MyA + MyB + MyC
            q = check_nonconforming_invariants(m)
            @test q.min_scaled_jacobian == 1.0
        end
    end

    # ---- 3D coarse face split among a 2×2 grid of finer blocks -----
    # Exercises a face touching four neighbour blocks, hanging face/edge
    # nodes, and the central x-edge where all four blocks meet (the
    # diagonal pair share only that edge).
    @testset "make_split_hex_mesh" begin
        for (MxA, MyzA, Mr, Mf) in ((1, 2, 1, 2), (2, 3, 1, 2), (1, 2, 1, 3),
                                    (1, 2, 2, 2), (1, 1, 3, 2))
            m = make_split_hex_mesh(Float64, MxA, MyzA, Mr, Mf)
            @test !is_conforming(m)
            @test m.Ne == MxA * MyzA^2 + 4 * Mr * Mf^2
            @test n_mortar_faces(m.mortar) == MyzA^2 + 4 * Mf^2
            q = check_nonconforming_invariants(m)
            @test q.min_scaled_jacobian == 1.0
        end
    end

    # ---- Binary-excision disk with a mortar fill (2D) --------------
    @testset "make_two_hole_disk_mortar_mesh" begin
        for (M, Mf) in ((2, 2), (4, 2), (3, 4), (8, 4))
            m = make_two_hole_disk_mortar_mesh(Float64, 0.3, 8.0, 1.0, M; M_f = Mf)
            @test !is_conforming(m)
            @test n_mortar_faces(m.mortar) > 0
            check_nonconforming_invariants(m)
        end
        # Compactified: relaxed (i⁰ outer vertices are at infinity).
        mc = make_two_hole_disk_mortar_mesh(Float64, 0.3, Inf, 1.0, 4; M_f = 2)
        @test !is_conforming(mc)
        for e in 1:mc.Ne, f in 1:4
            mc.conn.neighbour[f, e] < 0 || continue
            @test sum(_seg_area_a, mortar_segments(mc, f, e)) == 1
        end
        fin = [Tuple(mc.vertex_coords[:, v]) for v in 1:n_vertices(mc)
               if all(isfinite, mc.vertex_coords[:, v])]
        @test length(unique(fin)) == length(fin)
        q = mesh_quality(mc)
        @test q.n_inverted == 0
        @test q.min_scaled_jacobian > 0
    end

    # ---- Binary-excision ball with a mortar fill -------------------
    # Real-world use of the split-face feature: fine near-hole cubes (M)
    # coupled to a coarse fill / outer cubed-sphere (M_f) through cube↔fill
    # and 9-way fill↔inflation mortars. The full invariant battery applies
    # to the finite-R2 mesh; the compactified i⁰ vertices sit at infinity
    # (non-unique coordinates by construction), so it gets a relaxed check.
    @testset "make_two_hole_ball_mortar_mesh" begin
        for (M, Mf) in ((2, 2), (4, 2), (3, 4))
            m = make_two_hole_ball_mortar_mesh(Float64, 0.3, 8.0, 1.0, M; M_f = Mf)
            @test !is_conforming(m)
            @test n_mortar_faces(m.mortar) > 0
            check_nonconforming_invariants(m)
        end

        # Compactified: relaxed invariants (skip the unique-coordinate check —
        # all i⁰ outer-face vertices are at infinity — but require finite
        # vertices distinct and no inverted finite elements).
        mc = make_two_hole_ball_mortar_mesh(Float64, 0.3, Inf, 1.0, 4; M_f = 2)
        @test !is_conforming(mc)
        for e in 1:mc.Ne, f in 1:6
            nb = mc.conn.neighbour[f, e]; bd = mc.conn.bdry[f, e]
            @test (nb > 0) + (nb == 0 && bd != 0) + (nb < 0) == 1
            nb < 0 || continue
            segs = mortar_segments(mc, f, e)
            @test sum(_seg_area_a, segs) == 1
        end
        fin = [Tuple(mc.vertex_coords[:, v]) for v in 1:n_vertices(mc)
               if all(isfinite, mc.vertex_coords[:, v])]
        @test length(unique(fin)) == length(fin)     # finite vertices distinct
        q = mesh_quality(mc)                          # skips non-finite samples
        @test q.n_inverted == 0
        @test q.min_scaled_jacobian > 0
    end

    # ---- Single-excision (one-hole) mortar meshes ------------------
    # The single centred hole gives a symmetric cube/square: all cube↔fill
    # faces are coincident, and M_f has no parity constraint (odd M_f works).
    @testset "make_one_hole_ball_mortar_mesh" begin
        for (M, Mf) in ((2, 2), (4, 2), (3, 3), (8, 4))   # incl. odd M_f
            m = make_one_hole_ball_mortar_mesh(Float64, 0.3, 8.0, M; M_f = Mf)
            @test !is_conforming(m)
            @test n_mortar_faces(m.mortar) > 0
            check_nonconforming_invariants(m)
        end
        mc = make_one_hole_ball_mortar_mesh(Float64, 0.3, Inf, 4; M_f = 2)
        @test !is_conforming(mc)
        fin = [Tuple(mc.vertex_coords[:, v]) for v in 1:n_vertices(mc)
               if all(isfinite, mc.vertex_coords[:, v])]
        @test length(unique(fin)) == length(fin)
        q = mesh_quality(mc); @test q.n_inverted == 0; @test q.min_scaled_jacobian > 0
    end

    @testset "make_one_hole_disk_mortar_mesh" begin
        for (M, Mf) in ((2, 2), (4, 2), (3, 3), (8, 4))   # incl. odd M_f
            m = make_one_hole_disk_mortar_mesh(Float64, 0.3, 8.0, M; M_f = Mf)
            @test !is_conforming(m)
            @test n_mortar_faces(m.mortar) > 0
            check_nonconforming_invariants(m)
        end
        mc = make_one_hole_disk_mortar_mesh(Float64, 0.3, Inf, 4; M_f = 2)
        @test !is_conforming(mc)
        fin = [Tuple(mc.vertex_coords[:, v]) for v in 1:n_vertices(mc)
               if all(isfinite, mc.vertex_coords[:, v])]
        @test length(unique(fin)) == length(fin)
        q = mesh_quality(mc); @test q.n_inverted == 0; @test q.min_scaled_jacobian > 0
    end

    # ---- ASYMMETRIC binary-excision mortar meshes (different radii /
    #      positions). Holes sit at the EXACT d1,d2; a conforming TrilinearHex
    #      / BilinearQuad transition ring absorbs the midpoint offset out to
    #      the origin-centred outer ring, so only cube↔fill carries hanging
    #      nodes. ---------------------------------------------------------
    @testset "make_asymmetric_two_hole_ball_mortar_mesh" begin
        # gap mode (default L): different radii, asymmetric off-centre pair.
        m = make_asymmetric_two_hole_ball_mortar_mesh(Float64, 0.2, 0.4, 20.0,
                                                      -0.7, 1.3, 8; M_f = 4)
        @test !is_conforming(m)
        @test n_mortar_faces(m.mortar) > 0
        check_nonconforming_invariants(m)
        @test n_patches(m) == 73                 # 12 hole + 43 fill + 6 trans + 6 infl + 6 shell
        @test count(==(TrilinearHex), [pd.kind for pd in m.patch_desc]) == 6
        # holes honoured EXACTLY (never snapped), with the given distinct radii.
        @test m.patch_desc[1].inflation.center == (-0.7, 0.0, 0.0)
        @test m.patch_desc[7].inflation.center == ( 1.3, 0.0, 0.0)
        @test m.patch_desc[1].inflation.R1 == 0.2
        @test m.patch_desc[7].inflation.R1 == 0.4
        # far field beyond the transition is fully conforming: no Shell patch
        # face is a mortar (only its outer boundary face).
        for e in 1:m.Ne, f in 1:6
            m.patch_desc[m.patch_id[e]].kind === Shell || continue
            @test m.conn.neighbour[f, e] ≥ 0
        end
        # touching mode (L = s/2): the cubes meet at a seam.
        mt = make_asymmetric_two_hole_ball_mortar_mesh(Float64, 0.2, 0.4, 20.0,
                                                       -0.6, 0.6, 8; M_f = 4, L = 0.6)
        @test !is_conforming(mt)
        @test n_patches(mt) == 56                # 12 + 26 + 6 + 6 + 6
        check_nonconforming_invariants(mt)
        # symmetric input (Mx = 0): the transition is undistorted.
        check_nonconforming_invariants(
            make_asymmetric_two_hole_ball_mortar_mesh(Float64, 0.3, 0.3, 20.0,
                                                      -1.0, 1.0, 8; M_f = 4))
        # distortion control: a larger A_out raises the minimum scaled Jacobian.
        q1 = mesh_quality(make_asymmetric_two_hole_ball_mortar_mesh(
                 Float64, 0.2, 0.4, 30.0, -0.7, 1.3, 8; M_f = 4, A_out = 3.6))
        q2 = mesh_quality(make_asymmetric_two_hole_ball_mortar_mesh(
                 Float64, 0.2, 0.4, 30.0, -0.7, 1.3, 8; M_f = 4, A_out = 6.0))
        @test q2.min_scaled_jacobian > q1.min_scaled_jacobian
        # compactified outer boundary (R_out = Inf): relaxed invariants.
        mc = make_asymmetric_two_hole_ball_mortar_mesh(Float64, 0.2, 0.4, Inf,
                                                       -0.7, 1.3, 6; M_f = 4)
        @test !is_conforming(mc)
        for e in 1:mc.Ne, f in 1:6
            nb = mc.conn.neighbour[f, e]; bd = mc.conn.bdry[f, e]
            @test (nb > 0) + (nb == 0 && bd != 0) + (nb < 0) == 1
            nb < 0 || continue
            @test sum(_seg_area_a, mortar_segments(mc, f, e)) == 1
        end
        fin = [Tuple(mc.vertex_coords[:, v]) for v in 1:n_vertices(mc)
               if all(isfinite, mc.vertex_coords[:, v])]
        @test length(unique(fin)) == length(fin)
        qc = mesh_quality(mc); @test qc.n_inverted == 0; @test qc.min_scaled_jacobian > 0
        # errors: M_f must be even; the two holes must be at distinct positions.
        @test_throws AssertionError make_asymmetric_two_hole_ball_mortar_mesh(
            Float64, 0.2, 0.4, 20.0, -0.7, 1.3, 8; M_f = 3)
        @test_throws AssertionError make_asymmetric_two_hole_ball_mortar_mesh(
            Float64, 0.2, 0.4, 20.0, 0.5, 0.5, 8; M_f = 4)
    end

    @testset "make_asymmetric_two_hole_disk_mortar_mesh" begin
        m = make_asymmetric_two_hole_disk_mortar_mesh(Float64, 0.2, 0.4, 20.0,
                                                      -0.7, 1.3, 8; M_f = 4)
        @test !is_conforming(m)
        @test n_mortar_faces(m.mortar) > 0
        check_nonconforming_invariants(m)
        @test n_patches(m) == 33                 # 8 + 13 + 4 + 4 + 4
        @test count(==(BilinearQuad), [pd.kind for pd in m.patch_desc]) == 4
        @test m.patch_desc[1].inflation.center == (-0.7, 0.0)
        @test m.patch_desc[5].inflation.center == ( 1.3, 0.0)
        @test m.patch_desc[1].inflation.R1 == 0.2
        @test m.patch_desc[5].inflation.R1 == 0.4
        for e in 1:m.Ne, f in 1:4
            m.patch_desc[m.patch_id[e]].kind === Shell || continue
            @test m.conn.neighbour[f, e] ≥ 0
        end
        mt = make_asymmetric_two_hole_disk_mortar_mesh(Float64, 0.2, 0.4, 20.0,
                                                       -0.6, 0.6, 8; M_f = 4, L = 0.6)
        @test !is_conforming(mt)
        @test n_patches(mt) == 28                # 8 + 8 + 4 + 4 + 4
        check_nonconforming_invariants(mt)
        mc = make_asymmetric_two_hole_disk_mortar_mesh(Float64, 0.2, 0.4, Inf,
                                                       -0.7, 1.3, 6; M_f = 4)
        @test !is_conforming(mc)
        for e in 1:mc.Ne, f in 1:4
            mc.conn.neighbour[f, e] < 0 || continue
            @test sum(_seg_area_a, mortar_segments(mc, f, e)) == 1
        end
        fin = [Tuple(mc.vertex_coords[:, v]) for v in 1:n_vertices(mc)
               if all(isfinite, mc.vertex_coords[:, v])]
        @test length(unique(fin)) == length(fin)
        qc = mesh_quality(mc); @test qc.n_inverted == 0; @test qc.min_scaled_jacobian > 0
        @test_throws AssertionError make_asymmetric_two_hole_disk_mortar_mesh(
            Float64, 0.2, 0.4, 20.0, -0.7, 1.3, 8; M_f = 3)
    end

    # ---- Precision robustness --------------------------------------
    @testset "Float32" begin
        m = make_nonconforming_quad_mesh(Float32, 1, 2, 3)
        @test !is_conforming(m)
        check_nonconforming_invariants(m)
        m2 = make_split_quad_mesh(Float32, 1, 2, 1, 2, 3)
        @test !is_conforming(m2)
        check_nonconforming_invariants(m2)
        m3 = make_two_hole_ball_mortar_mesh(Float32, 0.3f0, 8.0f0, 1.0f0, 2; M_f = 2)
        @test !is_conforming(m3)
        check_nonconforming_invariants(m3)
        m4 = make_two_hole_disk_mortar_mesh(Float32, 0.3f0, 8.0f0, 1.0f0, 2; M_f = 2)
        @test !is_conforming(m4)
        check_nonconforming_invariants(m4)
        m5 = make_one_hole_ball_mortar_mesh(Float32, 0.3f0, 8.0f0, 2; M_f = 2)
        @test !is_conforming(m5)
        check_nonconforming_invariants(m5)
        m6 = make_one_hole_disk_mortar_mesh(Float32, 0.3f0, 8.0f0, 2; M_f = 2)
        @test !is_conforming(m6)
        check_nonconforming_invariants(m6)
        m7 = make_asymmetric_two_hole_ball_mortar_mesh(Float32, 0.2f0, 0.4f0,
                                                       20.0f0, -0.7f0, 1.3f0, 2; M_f = 2)
        @test !is_conforming(m7)
        check_nonconforming_invariants(m7)
        m8 = make_asymmetric_two_hole_disk_mortar_mesh(Float32, 0.2f0, 0.4f0,
                                                       20.0f0, -0.7f0, 1.3f0, 2; M_f = 2)
        @test !is_conforming(m8)
        check_nonconforming_invariants(m8)
    end
end
