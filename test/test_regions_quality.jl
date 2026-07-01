# Region classification (`element_region`, `regional_reduce`) and the adaptive-refinement
# quality helpers (`mesh_quality_report` C1 guard, `select_quality_mesh` C2 selector) on the
# excised-ball mortar meshes.

using HexMeshes
using HexMeshes: REGIONS, element_region, regional_reduce, mesh_quality, mesh_quality_report,
                 select_quality_mesh
using Test

@testset "regions + quality helpers" begin
    devnull_io = IOBuffer()

    @testset "element_region: one-hole ball mortar" begin
        m = make_one_hole_ball_mortar_mesh(Float64, 0.5, Inf, 4; M_f = 2, M_h = 1, M_i = 1, M_s = 1)
        reg = element_region(m)
        @test length(reg) == m.Ne
        @test all(r -> r in REGIONS, reg)                     # every element classified
        @test Set(unique(reg)) == Set(REGIONS)                # all four regions present
        # hole elements sit near the excision (radius ≈ R1 = 0.5), shell elements far out
        # (sanity: at least some of each)
        @test count(==(:hole), reg) > 0
        @test count(==(:shell), reg) > 0
    end

    @testset "element_region: asymmetric two-hole ball mortar" begin
        m = make_asymmetric_two_hole_ball_mortar_mesh(Float64, 1.0, 1.0, Inf, -1.1, 1.1, 4;
                L = 1.1, A_in = 4.4, M_f = 2, M_h = 1, M_i = 1, M_s = 1,
                inner_bc = :dirichlet, outer_bc = :dirichlet)
        reg = element_region(m)
        @test length(reg) == m.Ne
        @test Set(unique(reg)) == Set(REGIONS)
        # two holes ⇒ the per-hole inflation count is even (split equally) and positive
        @test count(==(:hole), reg) > 0
        @test iseven(count(==(:hole), reg))
        # the Cartesian fill dominates the element budget of this near-conforming mesh
        @test count(==(:fill), reg) > count(==(:hole), reg)
    end

    @testset "regional_reduce" begin
        m = make_one_hole_ball_mortar_mesh(Float64, 0.5, Inf, 4; M_f = 2, M_h = 1, M_i = 1, M_s = 1)
        reg = element_region(m)
        field = map(r -> r === :hole ? 1.0 : r === :fill ? 0.1 :
                         r === :outer ? 0.5 : NaN, reg)        # shell = NaN (dropped)
        mx = regional_reduce(reg, field; reduce = maximum)
        @test mx[:hole] == 1.0
        @test mx[:outer] == 0.5
        @test isapprox(mx[:fill], 0.1)
        @test !haskey(mx, :shell)                              # all-NaN region omitted
        @test_throws DimensionMismatch regional_reduce(reg, field[1:end-1])
    end

    @testset "mesh_quality_report (C1 guard)" begin
        m = make_one_hole_ball_mortar_mesh(Float64, 0.5, Inf, 4; M_f = 2, M_h = 1, M_i = 1, M_s = 1)
        rep = mesh_quality_report(m; min_scaled_jacobian = 0.2, io = devnull_io, verbose = true)
        @test rep.ok                                          # this mesh is fine (min sJ ≈ 0.577)
        @test rep.n_inverted == 0
        @test rep.min_scaled_jacobian == mesh_quality(m).min_scaled_jacobian
        @test length(rep.worst_patches) ≤ 5
        # an impossible threshold flips ok=false without changing the metric
        rep2 = mesh_quality_report(m; min_scaled_jacobian = 0.99, io = devnull_io, verbose = false)
        @test !rep2.ok
        @test rep2.min_scaled_jacobian == rep.min_scaled_jacobian
    end

    @testset "select_quality_mesh (C2 selector)" begin
        build(A) = make_one_hole_ball_mortar_mesh(Float64, 0.5, Inf, 4; A = A,
                       M_f = 2, M_h = 1, M_i = 1, M_s = 1)
        sel = select_quality_mesh(build, (1.5, 2.0, 2.5); io = IOBuffer(), verbose = false)
        @test sel.mesh isa HexMeshes.Mesh
        @test length(sel.ranked) == 3
        # ranked best→worst by min scaled-J
        @test issorted([r.min_scaled_jacobian for r in sel.ranked]; rev = true)
        # chosen candidate has the best (max) min scaled-J among candidates
        @test sel.min_scaled_jacobian == maximum(r.min_scaled_jacobian for r in sel.ranked)
        # a build that always throws ⇒ informative error
        @test_throws ArgumentError select_quality_mesh(_ -> error("boom"), (1, 2); io = IOBuffer())
    end
end
