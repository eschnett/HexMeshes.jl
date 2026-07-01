# ----------------------------------------------------------------------
# Host-side mesh-quality diagnostics.
#
# Jacobian-based distortion metrics for curvilinear quad/hex meshes,
# computed from the analytic element Jacobian `J = ∂x/∂ξ`
# (`element_point_and_jac`) sampled at a tensor grid of reference points.
# All three metrics below are standard (Knupp's algebraic metrics / the
# Verdict library); the scaled Jacobian is the headline "distortedness".

"""
    mesh_quality(mesh::Mesh{D, T}; nodes = range(0, 1; length = 3)) → NamedTuple

Jacobian-based distortion metrics for a curvilinear quad/hex mesh, evaluated
at the tensor product of `nodes` (1D reference coordinates in `[0, 1]`) inside
every element via [`element_point_and_jac`](@ref). Pass the solver's GLL/Gauss
nodes for operator-relevant numbers; the default `[0, ½, 1]` per axis samples
corners, edge midpoints, and the centre (curvilinear `det J` is non-monotonic,
so corner-only sampling can miss an interior dip).

From the Jacobian `J` at each sample:

* **scaled Jacobian** `det(J) / ∏ᵢ‖J[:,i]‖ ∈ [-1, 1]` — orthogonality and
  non-degeneracy (`1` orthogonal coordinate lines, `0` collapsed, `< 0`
  inverted). Insensitive to anisotropy, so it flags shear/degeneracy without
  penalising intentional radial grading. This is the headline metric.
* **condition number** `κ = ‖J‖_F·‖J⁻¹‖_F / D ∈ [1, ∞)` (Knupp) — shape
  distortion (shear + anisotropy); `1` for an ideal square/cube.
* **aspect ratio** `σ_max/σ_min` (singular values of `J`) — pure anisotropy.

Returns `(; min_scaled_jacobian, max_condition_number, max_aspect_ratio,
n_inverted, per_patch, element_scaled_jacobian)`, where `per_patch[p]` is the
worst case over patch `p` and `element_scaled_jacobian[e]` is the per-element
minimum scaled Jacobian (for histograms / quantiles). Non-finite samples — e.g.
the i⁰ face of a compactified (`R2 = Inf`) shell, whose outer vertices are at
infinity — are skipped.
"""
function mesh_quality(mesh::Mesh{D, T};
                      nodes = range(zero(T), one(T); length = 3)) where {D, T}
    refs    = collect(T, nodes)
    samples = vec(collect(Iterators.product(ntuple(_ -> refs, Val(D))...)))
    np = n_patches(mesh)
    elem_sJ = fill(T(Inf), mesh.Ne)        # per-element min scaled Jacobian
    pp_sJ   = fill(T(Inf), np)             # per-patch worst (min) scaled Jacobian
    pp_cnd  = ones(T, np)                  # per-patch worst (max) condition number
    pp_asp  = ones(T, np)                  # per-patch worst (max) aspect ratio
    n_inverted = 0

    for e in 1:mesh.Ne
        p = Int(mesh.patch_id[e])
        inverted = false
        for s in samples
            ξ = SVector{D, T}(s)
            _, J = element_point_and_jac(mesh, e, ξ)
            all(isfinite, J) || continue          # skip i⁰ (compactified) samples
            dJ = det(J)
            cn = one(T)
            for i in 1:D
                cn *= norm(J[:, i])
            end
            sJ = cn > zero(T) ? dJ / cn : zero(T)
            isfinite(sJ) || continue
            sJ < zero(T) && (inverted = true)
            elem_sJ[e] = min(elem_sJ[e], sJ)
            if dJ > zero(T)
                κ = norm(J) * norm(inv(J)) / D
                isfinite(κ) && (pp_cnd[p] = max(pp_cnd[p], κ))
                σ = svdvals(J)
                asp = σ[end] > zero(T) ? σ[1] / σ[end] : T(Inf)
                isfinite(asp) && (pp_asp[p] = max(pp_asp[p], asp))
            end
        end
        inverted && (n_inverted += 1)
        pp_sJ[p] = min(pp_sJ[p], elem_sJ[e])
    end

    per_patch = [(min_scaled_jacobian  = pp_sJ[p],
                  max_condition_number = pp_cnd[p],
                  max_aspect_ratio     = pp_asp[p]) for p in 1:np]
    return (min_scaled_jacobian     = minimum(elem_sJ),
            max_condition_number    = maximum(pp_cnd),
            max_aspect_ratio        = maximum(pp_asp),
            n_inverted              = n_inverted,
            per_patch               = per_patch,
            element_scaled_jacobian = elem_sJ)
end

"""
    mesh_quality_report(mesh; nodes = range(0,1;length=3), min_scaled_jacobian = 0.2,
                        io = stderr, verbose = true) → NamedTuple

Quality **guard**: run [`mesh_quality`](@ref) and judge the mesh. Returns
`(; ok, min_scaled_jacobian, max_condition_number, n_inverted, worst_patches,
quality)`, where `ok` is `false` if any element is inverted or the minimum scaled
Jacobian is below `min_scaled_jacobian`, and `worst_patches` lists the (up to
five) patches with the lowest min scaled Jacobian. When `verbose`, prints a
one-line summary and the worst patches to `io`. Cheap — meant to be called at
every mesh build in an adaptive loop to catch distorted / folded meshes before
solving.
"""
function mesh_quality_report(mesh::Mesh{D, T};
                             nodes = range(zero(T), one(T); length = 3),
                             min_scaled_jacobian::Real = 0.2,
                             io::IO = stderr, verbose::Bool = true) where {D, T}
    q = mesh_quality(mesh; nodes = nodes)
    order = sortperm([pp.min_scaled_jacobian for pp in q.per_patch])
    nworst = min(5, length(order))
    worst_patches = [(patch = p,
                      min_scaled_jacobian = q.per_patch[p].min_scaled_jacobian,
                      max_condition_number = q.per_patch[p].max_condition_number)
                     for p in order[1:nworst]]
    ok = q.n_inverted == 0 && q.min_scaled_jacobian ≥ T(min_scaled_jacobian)
    if verbose
        status = ok ? "OK" : "POOR"
        println(io, "mesh_quality [$status]: min scaled-J = ",
                round(q.min_scaled_jacobian; digits = 4),
                " (threshold ", min_scaled_jacobian, "), ",
                q.n_inverted, " inverted, max cond = ",
                round(q.max_condition_number; digits = 2))
        for w in worst_patches
            println(io, "    patch ", w.patch, ": min scaled-J = ",
                    round(w.min_scaled_jacobian; digits = 4),
                    ", cond = ", round(w.max_condition_number; digits = 2))
        end
    end
    return (; ok, min_scaled_jacobian = q.min_scaled_jacobian,
            max_condition_number = q.max_condition_number,
            n_inverted = q.n_inverted, worst_patches, quality = q)
end

"""
    select_quality_mesh(build, candidates; nodes = range(0,1;length=3),
                        require_noninverted = true, io = stderr, verbose = false)
        → NamedTuple

Quality-aware **construction**: evaluate `build(c)::Mesh` for each `c` in
`candidates` and return the mesh MAXIMISING the minimum scaled Jacobian.
`candidates` is any iterable of build parameters (e.g. `NamedTuple`s of the
over-free geometry scalars `A`, `L`, `R_mid`, … that the solution does not
otherwise pin down). Meshes with inverted elements are rejected when
`require_noninverted` (unless all candidates are inverted, in which case the
least-bad is returned). Returns `(; mesh, candidate, min_scaled_jacobian,
quality, ranked)` with `ranked` best→worst as `(candidate, min_scaled_jacobian,
n_inverted)`. A `build` call that throws drops that candidate.
"""
function select_quality_mesh(build, candidates;
                             nodes = nothing, require_noninverted::Bool = true,
                             io::IO = stderr, verbose::Bool = false)
    best = nothing
    ranked = Tuple{Any, Float64, Int}[]
    for c in candidates
        local mesh
        try
            mesh = build(c)
        catch err
            verbose && println(io, "select_quality_mesh: candidate ", c, " failed: ", err)
            continue
        end
        q = nodes === nothing ? mesh_quality(mesh) : mesh_quality(mesh; nodes = nodes)
        push!(ranked, (c, Float64(q.min_scaled_jacobian), q.n_inverted))
        # prefer non-inverted; among a tier, prefer larger min scaled-J
        tier(nq) = (require_noninverted && nq[3] > 0) ? 0 : 1
        better = best === nothing ||
                 tier((c, q.min_scaled_jacobian, q.n_inverted)) > tier(best.rank) ||
                 (tier((c, q.min_scaled_jacobian, q.n_inverted)) == tier(best.rank) &&
                  q.min_scaled_jacobian > best.min_scaled_jacobian)
        if better
            best = (; mesh, candidate = c, min_scaled_jacobian = Float64(q.min_scaled_jacobian),
                    quality = q, rank = (c, q.min_scaled_jacobian, q.n_inverted))
        end
    end
    best === nothing && throw(ArgumentError("select_quality_mesh: every candidate failed to build"))
    sort!(ranked; by = r -> (r[3] > 0 ? 0 : 1, r[2]), rev = true)
    if verbose
        println(io, "select_quality_mesh: chose ", best.candidate,
                " (min scaled-J = ", round(best.min_scaled_jacobian; digits = 4), ")")
    end
    return (; best.mesh, best.candidate, best.min_scaled_jacobian, best.quality,
            ranked = [(candidate = r[1], min_scaled_jacobian = r[2], n_inverted = r[3]) for r in ranked])
end
