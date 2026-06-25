# ----------------------------------------------------------------------
# 2D one-hole disk mesh with a MORTAR fill — the single-excision analog of
# `make_two_hole_disk_mortar_mesh`, and the 2D analog of
# `make_one_hole_ball_mortar_mesh`. A disk `|x| ≤ R2` with ONE circular hole
# of radius `R1` centred at the origin, wrapped by a fine cubed-circle and
# coupled to a coarse axis-aligned fill through non-conforming mortar
# interfaces (fine near-hole resolution `M` decouples from coarse `M_f`).
#
# Single centred hole ⇒ symmetric hole-square `[-L,L]²` (no 2:1 rectangle, no
# `x = 0` seam, no separation `d`): every square↔fill edge is COINCIDENT (no
# split-face links there), and `M_f` has no parity constraint. Split-face
# links are still used at fill↔inflation.
#
# Patch groups (inside → outside), 20 patches:
#  1. 4 `PatchInflation` — circle `R1` (reversed radial) → square `[-L,L]²`, fine `M`.
#  2. 8 `PatchCubic`      — fill of `[-A,A]² ∖ [-L,L]²` (3×3 grid minus centre), `M_f`.
#  3. 4 `PatchInflation`  — square `A` → circle `R_mid`, coarse `M_f`.
#  4. 4 `PatchShell`      — `R_mid` → `R2` (i⁰ if `R2 = Inf`), coarse `M_f`.
#
# Reuses `_HOLE_INFL_TANGENTIAL_2D` (within-hole wiring, from
# two_hole_disk_mortar.jl) and `_INFLATION_NEIGHBOUR_2D` (outer ring, from
# inflated_square.jl).

"""
    make_one_hole_disk_mortar_mesh(::Type{T}, R1, R2, M; kwargs...) → Mesh{2, T}

Build a quad mesh of the disk `|x| ≤ R2` with a single circular hole of radius
`R1` centred at the origin — the single-excision analog of
[`make_two_hole_disk_mortar_mesh`](@ref) and the 2D analog of
[`make_one_hole_ball_mortar_mesh`](@ref).

The hole circle is wrapped by 4 `Inflation` patches (circle → square of
half-side `L`); the gap to the big square `[-A,A]²` is filled by 8 coarse
`Cubic` boxes (a 3×3 grid minus the central hole-square cell); an outer ring of
4 `Inflation` + 4 `Shell` patches maps the big square out through circle
`R_mid` to the outer circle `R2`.

The near field uses `M` cells per hole-square edge; the fill + outer ring use
`M_f` cells per hole-square edge (square↔fill jump `M : M_f`, `M_f`
unrestricted). The big-square half-side `A` is snapped to the fill grid; the
only non-conforming (hanging-node) interface is square↔fill.

Geometry knobs: `L` (hole-square half-side, default `1.5·R1`, requires
`R1 < L`); `A` (big-square half-side, default `2L`, requires `A > L`); `R_mid`
(inflation/shell interface, default `1.5·√2·A`, requires `√2·A < R_mid < R2`).
Radial counts `M_h`/`M_i`/`M_s` default from the relevant spacing; `M_s`
defaults to `M_f` when `R2 = Inf`. The hole circle is tagged `inner_bc`
(default `:excision`); the outer circle `outer_bc` (default `:dirichlet`).
"""
function make_one_hole_disk_mortar_mesh(::Type{T}, R1::Real, R2::Real, M::Int;
                            L::Union{Nothing, Real} = nothing,
                            A::Union{Nothing, Real} = nothing,
                            R_mid::Union{Nothing, Real} = nothing,
                            M_f::Union{Nothing, Int} = nothing,
                            M_h::Union{Nothing, Int} = nothing,
                            M_i::Union{Nothing, Int} = nothing,
                            M_s::Union{Nothing, Int} = nothing,
                            outer_bc::Symbol = :dirichlet,
                            inner_bc::Symbol = :excision) where {T}
    skel = _one_hole_disk_mortar_skeleton(T, R1, R2, M; L, A, R_mid,
                                          M_f, M_h, M_i, M_s, outer_bc, inner_bc)
    return _skeleton_to_mesh(skel)
end

function _one_hole_disk_mortar_skeleton(::Type{T}, R1::Real, R2::Real, M::Int;
                            L::Union{Nothing, Real} = nothing,
                            A::Union{Nothing, Real} = nothing,
                            R_mid::Union{Nothing, Real} = nothing,
                            M_f::Union{Nothing, Int} = nothing,
                            M_h::Union{Nothing, Int} = nothing,
                            M_i::Union{Nothing, Int} = nothing,
                            M_s::Union{Nothing, Int} = nothing,
                            outer_bc::Symbol = :dirichlet,
                            inner_bc::Symbol = :excision) where {T}
    outer_tag = _bc_tag(outer_bc; outer = true)
    inner_tag = _bc_tag(inner_bc; outer = false)
    @assert M ≥ 1
    @assert R1 > 0
    @assert R2 > 0

    R1f = Float64(R1);  R2f = Float64(R2)
    Lf  = L === nothing ? 1.5 * R1f : Float64(L)
    @assert R1f < Lf  "hole circle must fit in its square: R1 < L"

    Mf = M_f === nothing ? M : M_f
    @assert Mf ≥ 1

    hf = 2 * Lf / Mf
    Af_req = A === nothing ? 2 * Lf : Float64(A)
    @assert Af_req > Lf  "big square must contain the hole square (A > L)"
    n_e = max(1, round(Int, (Af_req - Lf) / hf))
    Af  = Lf + n_e * hf
    N   = 2 * n_e + Mf

    Rmf = R_mid === nothing ? 1.5 * sqrt(2.0) * Af : Float64(R_mid)
    @assert sqrt(2.0) * Af < Rmf  "R_mid must enclose the big-square corner (√2·A)"
    @assert isinf(R2f) || Rmf < R2f  "R_mid must be inside the outer circle R2"

    Mh = M_h === nothing ? max(1, round(Int, (Lf - R1f) / (2 * Lf / M))) : M_h
    Mi = M_i === nothing ?
         max(1, round(Int, (Rmf - (1 + sqrt(2.0)) / 2 * Af) / hf)) : M_i
    Ms = M_s !== nothing ? M_s :
         isinf(R2f) ? Mf :
         max(1, round(Int, (R2f - Rmf) / hf))
    @assert Mh ≥ 1 && Mi ≥ 1 && Ms ≥ 1

    Lv = T(Lf);  Av = T(Af);  Rmv = T(Rmf);  R1v = T(R1f);  R2v = T(R2f)
    z = zero(T);  o = one(T)

    g  = (-Av, -Lv, Lv, Av)
    ng = (n_e, Mf, n_e)

    # ----- patch ids -------------------------------------------------------
    fill_ids = Dict{NTuple{2, Int}, Int}()
    let p = 4
        for j in 1:3, i in 1:3
            (i, j) == (2, 2) && continue            # centre = hole square
            p += 1
            fill_ids[(i, j)] = p
        end
    end                                             # 5..12
    inflid(dir) = 12 + dir                          # 13..16
    shellid(dir) = 16 + dir                         # 17..20
    npatch = 20

    patches = Vector{PatchDesc{2, T}}(undef, npatch)

    # 1. Hole inflations (reversed radial, centred at the origin).
    for dir in 1:4
        patches[dir] =
            PatchDesc(PatchInflation{2, T}((Mh, M), Int8(dir),
                                           o, z, -o, o, z, z, Lv, R1v, (z, z)))
    end
    # 2. Fill boxes.
    for ((i, j), p) in fill_ids
        patches[p] = PatchDesc(PatchCubic{2, T}((ng[i], ng[j]),
                                                (g[i],   g[j]),
                                                (g[i+1], g[j+1])))
    end
    # 3–4. Outer inflation + shell (uniform tangential N).
    for dir in 1:4
        patches[inflid(dir)] =
            PatchDesc(PatchInflation{2, T}((Mi, N), Int8(dir),
                                           z, o, -o, o, z, z, Av, Rmv))
        patches[shellid(dir)] =
            PatchDesc(PatchShell{2, T}((Ms, N), Int8(dir),
                                       z, o, -o, o, z, z, Rmv, R2v))
    end

    faces = Matrix{Vector{FaceLink}}(undef, 4, npatch)

    # ----- interval sub-rectangles (edge-local, denominator N) -------------
    gb = (0, n_e, n_e + Mf, N)
    gint(t) = (gb[t], gb[t + 1], N)
    gint_rev(t) = (N - gb[t + 1], N - gb[t], N)
    # b-interval of inflation edge 1 covered by fill box (i,j) on big-square
    # edge `dir`; the D₁ reversal for -x/+y flips b vs the physical axis.
    function piece_b(dir, i, j)
        dir == 1 ? [gint(j)]     :                  # +x: b ↔ +y
        dir == 2 ? [gint_rev(j)] :                  # -x: b ↔ -y
        dir == 3 ? [gint_rev(i)] :                  # +y: b ↔ -x
                   [gint(i)]                        # -y: b ↔ +x
    end

    # ----- 1. Hole patches: circle boundary + within-hole tangential -------
    for dir in 1:4
        faces[1, dir] = boundary_link(inner_tag)    # circle (excision)
    end
    for (ds, fs, dn, fn) in _HOLE_INFL_TANGENTIAL_2D
        faces[fs, ds] = interior_link(dn, fn, 0)
        faces[fn, dn] = interior_link(ds, fs, 0)
    end

    # ----- square↔fill: all 4 edges coincident (no split) ------------------
    cubefill = ((1, (3, 2), 1, 0),   # +x → +x fill box -x edge
                (2, (1, 2), 2, 1),   # -x → -x fill box +x edge
                (3, (2, 3), 3, 1),   # +y
                (4, (2, 1), 4, 0))   # -y
    fill_cube_links = Dict{Tuple{Int, Int}, Vector{FaceLink}}()
    for (dir, ij, ff, oo) in cubefill
        fp = fill_ids[ij]
        faces[2, dir] = nonconforming_link(fp, ff, oo)
        fill_cube_links[(fp, ff)] = nonconforming_link(dir, 2, oo)
    end

    # ----- 2. Fill boxes: fill↔fill, fill↔hole-square, fill↔inflation -------
    CUBE_FACE_TO_DIR      = (2, 1, 4, 3)
    CUBE_FACE_ORIENTATION = (Int8(1), Int8(0), Int8(0), Int8(1))
    OPP = (2, 1, 4, 3)
    for ((i, j), p) in fill_ids
        idx = (i, j)
        for f in 1:4
            fa  = (f + 1) ÷ 2
            low = isodd(f)
            ni  = ntuple(a -> a == fa ? (low ? idx[a] - 1 : idx[a] + 1) : idx[a], 2)
            if ni[fa] < 1 || ni[fa] > 3
                dir = CUBE_FACE_TO_DIR[f]
                oo  = CUBE_FACE_ORIENTATION[f]
                pc  = piece_b(dir, i, j)
                faces[f, p] = [nonconforming_sublink(inflid(dir), 1, oo; nbr_rect = pc)]
            elseif ni == (2, 2)
                faces[f, p] = fill_cube_links[(p, f)]
            else
                faces[f, p] = interior_link(fill_ids[ni], OPP[f], 0)
            end
        end
    end

    # ----- 3. Outer inflation: edge 1 split to fill, edge 2 → shell,
    #          edges 3–4 → neighbour inflation (reuse inflated_square wiring). --
    dir_axis      = (1, 1, 2, 2)
    dir_pin       = (3, 1, 3, 1)
    dir_fill_face = (2, 1, 4, 3)
    for dir in 1:4
        ip = inflid(dir)
        oo = (dir == 2 || dir == 3) ? Int8(1) : Int8(0)
        ff = dir_fill_face[dir]
        fa = dir_axis[dir];  pin = dir_pin[dir]
        sub = FaceLink[]
        for j in 1:3, i in 1:3
            ij = (i, j)
            ij[fa] == pin || continue
            ij == (2, 2) && continue
            push!(sub, nonconforming_sublink(fill_ids[ij], ff, oo;
                                             self_rect = piece_b(dir, i, j)))
        end
        faces[1, ip] = sub
        faces[2, ip] = interior_link(shellid(dir), 1, 0)
        for f in 3:4
            nd, nf = _INFLATION_NEIGHBOUR_2D[dir][f - 2]
            faces[f, ip] = interior_link(inflid(nd), nf, 0)
        end
    end

    # ----- 4. Outer shell: edge 1 → inflation, edge 2 boundary, 3–4 → shell.
    for dir in 1:4
        sp = shellid(dir)
        faces[1, sp] = interior_link(inflid(dir), 2, 0)
        faces[2, sp] = boundary_link(outer_tag)
        for f in 3:4
            nd, nf = _INFLATION_NEIGHBOUR_2D[dir][f - 2]
            faces[f, sp] = interior_link(shellid(nd), nf, 0)
        end
    end

    return SkeletonMesh{2, T}(patches, faces)
end
