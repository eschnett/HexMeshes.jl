using Test
using HexMeshes

@testset "HexMeshes" begin
    include("test_mesh_1d.jl")
    include("test_mesh_2d.jl")
    include("test_mesh_3d.jl")
    include("test_precision.jl")
    include("test_periodic.jl")
    include("test_interp_grad.jl")
    include("test_nonconforming.jl")
    include("test_regions_quality.jl")
end
