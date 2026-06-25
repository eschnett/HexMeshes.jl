# ----------------------------------------------------------------------
# 3D one-ball mesh with a MORTAR fill — the single-excision analog of
# `make_two_hole_ball_mortar_mesh`. A ball `|x| ≤ R2` with ONE spherical
# hole of radius `R1` centred at the origin, wrapped by a fine cubed-sphere
# and coupled to a coarse axis-aligned fill through non-conforming mortar
# interfaces (so the fine near-hole resolution `M` decouples from a coarse
# far-field resolution `M_f`).
#
# This is the simpler sibling of the two-hole mortar mesh: the single hole
# sits at the origin, so its cube is the SYMMETRIC `[-L,L]³` (no 2:1
# cuboid, no `x = 0` seam, no separation `d`). Consequently every cube↔fill
# face is COINCIDENT — all cube↔fill seams are plain same-face mortars (no
# split-face links), and `M_f` has no parity constraint. Split-face links
# are still used at fill↔inflation, as in the two-hole mesh.
#
# Patch groups (inside → outside), 44 patches:
#  1. 6 `PatchInflation` — sphere `R1` (reversed radial) → cube `[-L,L]³`, fine `M`.
#  2. 26 `PatchCubic`     — fill of `[-A,A]³ ∖ [-L,L]³` (3×3×3 grid minus centre), `M_f`.
#  3. 6 `PatchInflation`  — cube `A` → sphere `R_mid`, coarse `M_f`.
#  4. 6 `PatchShell`      — `R_mid` → `R2` (i⁰ if `R2 = Inf`), coarse `M_f`.
#
# Reuses `_HOLE_INFL_TANGENTIAL` (within-hole wiring, from two_hole_ball_mortar.jl)
# and `_INFLATION_NEIGHBOUR` (outer ring, from inflated_cube.jl).

"""
    make_one_hole_ball_mortar_mesh(::Type{T}, R1, R2, M; kwargs...) → Mesh{3, T}

Build a hex mesh of the ball `|x| ≤ R2` with a single spherical hole of
radius `R1` centred at the origin — the single-excision analog of
[`make_two_hole_ball_mortar_mesh`](@ref).

The hole sphere is wrapped by 6 `Inflation` patches (sphere → cube of
half-side `L`); the gap to the big cube `[-A,A]³` is filled by 26 coarse
`Cubic` boxes (a 3×3×3 grid minus the central hole-cube cell); an outer ring
of 6 `Inflation` + 6 `Shell` patches maps the big cube out through sphere
`R_mid` to the outer sphere `R2`.

The near field uses `M` cells per hole-cube edge; the fill + outer ring use
`M_f` cells per hole-cube edge (so the cube↔fill resolution jump is `M : M_f`;
unlike the two-hole mesh, `M_f` is unrestricted). The big-cube half-side `A` is
snapped to the fill grid; the only non-conforming (hanging-node) interface is
cube↔fill.

Geometry knobs: `L` (hole-cube half-side, default `1.5·R1`, requires `R1 < L`);
`A` (big-cube half-side, default `2L`, requires `A > L`); `R_mid`
(inflation/shell interface, default `1.5·√3·A`, requires `√3·A < R_mid < R2`).
Radial counts `M_h` (hole inflation), `M_i` (outer inflation), `M_s` (shell)
default from the relevant spacing; `M_s` defaults to `M_f` when `R2 = Inf`
(compactified i⁰ outer boundary). The hole sphere is tagged `inner_bc` (default
`:excision`); the outer sphere `outer_bc` (default `:dirichlet`).
"""
function make_one_hole_ball_mortar_mesh(::Type{T}, R1::Real, R2::Real, M::Int;
                            L::Union{Nothing, Real} = nothing,
                            A::Union{Nothing, Real} = nothing,
                            R_mid::Union{Nothing, Real} = nothing,
                            M_f::Union{Nothing, Int} = nothing,
                            M_h::Union{Nothing, Int} = nothing,
                            M_i::Union{Nothing, Int} = nothing,
                            M_s::Union{Nothing, Int} = nothing,
                            outer_bc::Symbol = :dirichlet,
                            inner_bc::Symbol = :excision) where {T}
    skel = _one_hole_ball_mortar_skeleton(T, R1, R2, M; L, A, R_mid,
                                          M_f, M_h, M_i, M_s, outer_bc, inner_bc)
    return _skeleton_to_mesh(skel)
end

function _one_hole_ball_mortar_skeleton(::Type{T}, R1::Real, R2::Real, M::Int;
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
    @assert R1f < Lf  "hole sphere must fit in its cube: R1 < L"

    Mf = M_f === nothing ? M : M_f
    @assert Mf ≥ 1

    hf = 2 * Lf / Mf                                # uniform fill cell size
    Af_req = A === nothing ? 2 * Lf : Float64(A)
    @assert Af_req > Lf  "big cube must contain the hole cube (A > L)"
    n_e = max(1, round(Int, (Af_req - Lf) / hf))    # end-interval cells
    Af  = Lf + n_e * hf                             # snapped big-cube half-side
    N   = 2 * n_e + Mf                              # face tangential count

    Rmf = R_mid === nothing ? 1.5 * sqrt(3.0) * Af : Float64(R_mid)
    @assert sqrt(3.0) * Af < Rmf  "R_mid must enclose the big-cube corner (√3·A)"
    @assert isinf(R2f) || Rmf < R2f  "R_mid must be inside the outer sphere R2"

    Mh = M_h === nothing ? max(1, round(Int, (Lf - R1f) / (2 * Lf / M))) : M_h
    Mi = M_i === nothing ?
         max(1, round(Int, (Rmf - (1 + sqrt(3.0)) / 2 * Af) / hf)) : M_i
    Ms = M_s !== nothing ? M_s :
         isinf(R2f) ? Mf :                          # compactified: no finite extent
         max(1, round(Int, (R2f - Rmf) / hf))
    @assert Mh ≥ 1 && Mi ≥ 1 && Ms ≥ 1

    Lv = T(Lf);  Av = T(Af);  Rmv = T(Rmf);  R1v = T(R1f);  R2v = T(R2f)
    z = zero(T);  o = one(T)

    # Symmetric grid: x,y,z split at ±L.
    g  = (-Av, -Lv, Lv, Av)
    ng = (n_e, Mf, n_e)

    # ----- patch ids -------------------------------------------------------
    fill_ids = Dict{NTuple{3, Int}, Int}()
    let p = 6
        for k in 1:3, j in 1:3, i in 1:3
            (i, j, k) == (2, 2, 2) && continue      # centre = hole cube
            p += 1
            fill_ids[(i, j, k)] = p
        end
    end                                             # 7..32
    inflid(dir) = 32 + dir                          # 33..38
    shellid(dir) = 38 + dir                         # 39..44
    npatch = 44

    patches = Vector{PatchDesc{3, T}}(undef, npatch)

    # 1. Hole inflations (reversed radial, centred at the origin).
    for dir in 1:6
        patches[dir] =
            PatchDesc(PatchInflation{3, T}((Mh, M, M), Int8(dir),
                                           o, z, -o, o, -o, o, Lv, R1v, (z, z, z)))
    end
    # 2. Fill boxes.
    for ((i, j, k), p) in fill_ids
        patches[p] = PatchDesc(PatchCubic{3, T}((ng[i], ng[j], ng[k]),
                                                (g[i],   g[j],   g[k]),
                                                (g[i+1], g[j+1], g[k+1])))
    end
    # 3–4. Outer inflation + shell (uniform tangential N).
    for dir in 1:6
        patches[inflid(dir)] =
            PatchDesc(PatchInflation{3, T}((Mi, N, N), Int8(dir),
                                           z, o, -o, o, -o, o, Av, Rmv))
        patches[shellid(dir)] =
            PatchDesc(PatchShell{3, T}((Ms, N, N), Int8(dir),
                                       z, o, -o, o, -o, o, Rmv, R2v))
    end

    faces = Matrix{Vector{FaceLink}}(undef, 6, npatch)

    # ----- interval sub-rectangles (face-local, denominator N) -------------
    gb = (0, n_e, n_e + Mf, N)
    gint(t) = (gb[t], gb[t + 1], N)
    # (b,c)-ordered piece of inflation face 1 covered by fill box (i,j,k) on
    # big-cube face `dir` (the cube↔inflation D₄ swap for -x,+y,-z reorders
    # the two tangent axes). The grid is symmetric, so all axes share `gint`.
    function piece_bc(dir, i, j, k)
        dir == 1 ? [gint(j), gint(k)] :             # +x: (b,c)=(y,z)
        dir == 2 ? [gint(k), gint(j)] :             # -x: (b,c)=(z,y)
        dir == 3 ? [gint(k), gint(i)] :             # +y: (b,c)=(z,x)
        dir == 4 ? [gint(i), gint(k)] :             # -y: (b,c)=(x,z)
        dir == 5 ? [gint(i), gint(j)] :             # +z: (b,c)=(x,y)
                   [gint(j), gint(i)]               # -z: (b,c)=(y,x)
    end

    # ----- 1. Hole patches: sphere boundary + within-hole tangential -------
    for dir in 1:6
        faces[1, dir] = boundary_link(inner_tag)    # sphere (excision)
    end
    for (ds, fs, dn, fn) in _HOLE_INFL_TANGENTIAL
        faces[fs, ds] = interior_link(dn, fn, 0)
        faces[fn, dn] = interior_link(ds, fs, 0)
    end

    # ----- cube↔fill: all 6 faces coincident (no split). Each hole-cube face
    #       (patch `dir`, face 2) meets one fill box on a coincident face; the
    #       orientation is the inflated_cube cube↔inflation D₄ convention. -----
    cubefill = ((1, (3, 2, 2), 1, 0),   # +x → +x fill box -x face
                (2, (1, 2, 2), 2, 5),   # -x → -x fill box +x face
                (3, (2, 3, 2), 3, 5),   # +y
                (4, (2, 1, 2), 4, 0),   # -y
                (5, (2, 2, 3), 5, 0),   # +z
                (6, (2, 2, 1), 6, 5))   # -z
    fill_cube_links = Dict{Tuple{Int, Int}, Vector{FaceLink}}()
    for (dir, ijk, ff, oo) in cubefill
        fp = fill_ids[ijk]
        faces[2, dir] = nonconforming_link(fp, ff, oo)
        fill_cube_links[(fp, ff)] = nonconforming_link(dir, 2, oo)
    end

    # ----- 2. Fill boxes: fill↔fill, fill↔hole-cube, fill↔inflation --------
    CUBE_FACE_TO_DIR      = (2, 1, 4, 3, 6, 5)
    CUBE_FACE_ORIENTATION = (Int8(5), Int8(0), Int8(0), Int8(5), Int8(5), Int8(0))
    OPP = (2, 1, 4, 3, 6, 5)
    for ((i, j, k), p) in fill_ids
        idx = (i, j, k)
        for f in 1:6
            fa  = (f + 1) ÷ 2
            low = isodd(f)
            ni  = ntuple(a -> a == fa ? (low ? idx[a] - 1 : idx[a] + 1) : idx[a], 3)
            if ni[fa] < 1 || ni[fa] > 3
                dir = CUBE_FACE_TO_DIR[f]
                oo  = CUBE_FACE_ORIENTATION[f]
                pc  = piece_bc(dir, i, j, k)
                faces[f, p] = [nonconforming_sublink(inflid(dir), 1, oo; nbr_rect = pc)]
            elseif ni == (2, 2, 2)
                faces[f, p] = fill_cube_links[(p, f)]
            else
                faces[f, p] = interior_link(fill_ids[ni], OPP[f], 0)
            end
        end
    end

    # ----- 3. Outer inflation: face 1 split to fill, face 2 → shell,
    #          faces 3–6 → neighbour inflation (reuse inflated_cube wiring). --
    dir_axis      = (1, 1, 2, 2, 3, 3)
    dir_low       = (false, true, false, true, false, true)
    dir_fill_face = (2, 1, 4, 3, 6, 5)
    for dir in 1:6
        ip = inflid(dir)
        oo = (dir == 2 || dir == 3 || dir == 6) ? Int8(5) : Int8(0)
        ff = dir_fill_face[dir]
        fa = dir_axis[dir];  pin = dir_low[dir] ? 1 : 3
        sub = FaceLink[]
        for k in 1:3, j in 1:3, i in 1:3
            ijk = (i, j, k)
            ijk[fa] == pin || continue
            ijk == (2, 2, 2) && continue
            push!(sub, nonconforming_sublink(fill_ids[ijk], ff, oo;
                                             self_rect = piece_bc(dir, i, j, k)))
        end
        faces[1, ip] = sub
        faces[2, ip] = interior_link(shellid(dir), 1, 0)
        for f in 3:6
            nd, nf = _INFLATION_NEIGHBOUR[dir][f - 2]
            faces[f, ip] = interior_link(inflid(nd), nf, 0)
        end
    end

    # ----- 4. Outer shell: face 1 → inflation, face 2 boundary, 3–6 → shell.
    for dir in 1:6
        sp = shellid(dir)
        faces[1, sp] = interior_link(inflid(dir), 2, 0)
        faces[2, sp] = boundary_link(outer_tag)
        for f in 3:6
            nd, nf = _INFLATION_NEIGHBOUR[dir][f - 2]
            faces[f, sp] = interior_link(shellid(nd), nf, 0)
        end
    end

    return SkeletonMesh{3, T}(patches, faces)
end
