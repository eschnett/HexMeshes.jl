# ----------------------------------------------------------------------
# Region classification for the excised-ball mortar meshes.
#
# An adaptive driver refines/coarsens per REGION (the mesh's resolution knobs are
# per-region: near-hole `M`, far-field `M_f`, radial layer counts `M_h`/`M_i`/`M_s`),
# so it needs to know which region each element belongs to. That is a fact about
# the mesh's patch structure, so it lives here next to `mesh_quality`.
#
# Four regions, keyed off the per-element patch descriptor:
#
#   :hole   — cube→excision-sphere inflation layer(s) around each black hole
#   :fill   — the Cartesian fill boxes between / around the holes
#   :outer  — the big-cube→intermediate-sphere inflation layer
#   :shell  — the outer spherical shell (→ i⁰ when compactified, R2 = Inf)

"""
    REGIONS

The four region labels an excised-ball mortar mesh element can carry, in
inner→outer order: `(:hole, :fill, :outer, :shell)`.
"""
const REGIONS = (:hole, :fill, :outer, :shell)

"""
    element_region(mesh::Mesh{D}) → Vector{Symbol}

Classify every element of an excised-ball mortar mesh into one of [`REGIONS`]
from its patch descriptor: a `Shell` patch → `:shell`, a `Cubic` patch →
`:fill`, and an `Inflation` patch split into `:hole` (sphere radius `R1` smaller
than the cube half-side `L` — a cube→excision-sphere bridge at a hole) vs
`:outer` (`R1 ≥ L` — the big-cube→intermediate-sphere bridge). Any other patch
kind falls back to `:fill`.

This is the map an adaptive driver aggregates a per-element indicator over to
decide which resolution knob to bump; see [`regional_reduce`](@ref).
"""
function element_region(mesh::Mesh{D}) where {D}
    reg = Vector{Symbol}(undef, mesh.Ne)
    @inbounds for e in 1:mesh.Ne
        pd = mesh.patch_desc[mesh.patch_id[e]]
        k = pd.kind
        reg[e] = if k === Shell
            :shell
        elseif k === Inflation
            pd.inflation.R1 < pd.inflation.L ? :hole : :outer
        else
            :fill
        end
    end
    return reg
end

"""
    regional_reduce(region, field; reduce = maximum, skipnan = true) → Dict{Symbol,Float64}

Aggregate a per-element `field` (e.g. a refinement indicator) by region, applying
`reduce` (default `maximum`) over the finite entries of each region. `NaN`
entries (skipped / out-of-window elements) are dropped when `skipnan`; a region
with no valid entries is omitted from the result.
"""
function regional_reduce(region::AbstractVector{Symbol}, field::AbstractVector;
                         reduce = maximum, skipnan::Bool = true)
    length(region) == length(field) ||
        throw(DimensionMismatch("region and field must have equal length"))
    out = Dict{Symbol, Float64}()
    for r in REGIONS
        vals = Float64[]
        @inbounds for e in eachindex(field)
            region[e] === r || continue
            v = Float64(field[e])
            (skipnan && isnan(v)) && continue
            push!(vals, v)
        end
        isempty(vals) || (out[r] = reduce(vals))
    end
    return out
end
