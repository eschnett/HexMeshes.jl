# ----------------------------------------------------------------------
# 3D ASYMMETRIC two-ball mesh with a MORTAR fill — a ball `|x| ≤ R_out`
# (centred at the origin) with two spherical holes of DIFFERENT radii
# `R1, R2` at DIFFERENT, exact x-centres `d1, d2` (the holes are collinear
# on the x-axis). The generalisation of `make_two_hole_ball_mortar_mesh`,
# which is restricted to equal radii placed symmetrically at `(±d/2,0,0)`.
#
# `d1, d2` are honoured EXACTLY (never snapped). Both holes are wrapped in
# cubes of the SAME half-side `L`, which is DERIVED from the separation
# `s = d2 − d1` so the near-field fill grid aligns: with `M_f` cells per
# cube side and `gap_cells ≥ 0` fill cells between the cubes,
# `h_f = s/(M_f + gap_cells)` and `L = M_f·h_f/2`. The near field is then
# symmetric about the midpoint `Mx = (d1+d2)/2` (offset only in x), but the
# outer sphere must be centred at the ORIGIN. A conforming "transition"
# shell of near-cubic `TrilinearHex` frustums (a second, box→box inflation
# ring) absorbs the x-offset between the midpoint-centred inner box
# `[Mx−A_in, Mx+A_in]³` and the origin-centred outer cube `[−A_out,A_out]³`.
#
# Patch groups (inside → outside):
#  1. Near field — 12 `Inflation` (2 holes × 6 dirs), REVERSED radial
#     (`a_lo=1` sphere, `a_hi=0` cube), each sphere `Rᵢ` → its cube of
#     half-side `L`. Fine resolution `M`. Two modes:
#       * touching (`gap_cells = 0`, `L = s/2`): the cubes meet at a seam;
#         the fill is a 3×3×3 grid minus the central 2:1 cuboid.
#       * gap (`gap_cells ≥ 1`): a fill gap separates the cubes; the fill
#         is a 5×3×3 grid minus the two cube cells, every cube face
#         coincident with one fill box.
#  2. Fill — coarse `Cubic` boxes (spacing `h_f`), centred at `Mx`.
#  3. Transition — 6 `TrilinearHex` frustums, inner box `A_in` (centre
#     `Mx`) → outer cube `A_out` (centre origin), wired exactly like an
#     inflation ring (`_INFLATION_NEIGHBOUR`).
#  4. Outer ring — 6 `Inflation` (cube `A_out` → sphere `R_mid`) + 6
#     `Shell` (`R_mid` → `R_out`, i⁰ if `R_out = Inf`), centred at origin.
#
# Interfaces — only cube↔fill carries hanging nodes (the `M : M_f` jump).
# fill↔transition and transition↔outer-inflation are matching-resolution
# (no hanging nodes); transition↔transition and the outer ring reuse the
# `inflated_cube` D₄ wiring. `M_f` must be even (the cubic inner box around
# the 2:1 cube region forces it, as in `make_two_hole_ball_mortar_mesh`).

# Corners of a box→box "inflation-convention" frustum for direction `dir`
# (1..6 = +x,−x,+y,−y,+z,−z), as 8 Gmsh-ordered triples with ξ = radial
# (a, inner→outer), η = b, ζ = c. The inner face (a = 0) sits on the inner
# box (half-side `H_in`, centre `cen_in`), the outer face (a = 1) on the
# outer cube (half-side `H_out`, centre origin). Built to match the
# `PatchInflation` parametrisation (`center + H·_patch_direction_vec`), so
# the resulting `TrilinearHex` shares the inflation's local axes and reuses
# all inflation wiring verbatim. The grid is monotone ⇒ `det J > 0`.
@inline function _box_box_frustum_corners(dir::Int, H_in::T, H_out::T,
                                          cen_in::NTuple{3, T}) where {T}
    z = zero(T)
    pt(a::Int, b::T, c::T) = begin
        vx, vy, vz = _patch_direction_vec(dir, b, c)
        H   = a == 0 ? H_in : H_out
        cen = a == 0 ? cen_in : (z, z, z)
        (cen[1] + H * vx, cen[2] + H * vy, cen[3] + H * vz)
    end
    mo = -one(T);  o = one(T)
    return (pt(0, mo, mo), pt(1, mo, mo), pt(1, o, mo), pt(0, o, mo),
            pt(0, mo, o),  pt(1, mo, o),  pt(1, o, o),  pt(0, o, o))
end

"""
    make_asymmetric_two_hole_ball_mortar_mesh(::Type{T}, R1, R2, R_out, d1, d2, M;
            kwargs...) → Mesh{3, T}

Build a hex mesh of the ball `|x| ≤ R_out` (centred at the origin) with two
spherical holes of radii `R1`, `R2` centred at the exact x-positions
`(d1, 0, 0)` and `(d2, 0, 0)` — the asymmetric 3D binary-excision domain,
generalising [`make_two_hole_ball_mortar_mesh`](@ref) (equal radii at
`±d/2`) to different radii and positions.

`d1, d2` are honoured exactly. Both holes are wrapped in cubes of the same
half-side `L`, which is DERIVED from the separation `s = d2 − d1` so the
coarse fill grid (spacing `h_f`) aligns: `h_f = s/(M_f + gap_cells)`,
`L = M_f·h_f/2`, where `M_f` is the cells-per-cube-side fill resolution and
`gap_cells` the number of fill cells between the cubes. `L` defaults to a
target `min(1.5·max(R1,R2), s/2)` and is snapped to the feasible value; pass
`L` to override the target. `gap_cells = 0` makes the cubes touch
(`L = s/2`); `gap_cells ≥ 1` opens a fill gap.

The near field is symmetric about the midpoint `Mx = (d1+d2)/2`; a conforming
transition shell of `TrilinearHex` frustums absorbs the x-offset out to the
origin-centred outer cube, keeping the outer sphere `R_out` centred at the
origin. The only non-conforming (hanging-node) interface is cube↔fill (the
`M : M_f` jump).

Geometry knobs: `L` (cube-half-side target); `A_in` (inner-box half-side,
default `2·(s/2 + L)`); `A_out` (outer-cube half-side, default
`A_in + max(h_f, 2·|Mx|)`, which bounds the transition element distortion —
raise it to reduce distortion); `R_mid` (default `1.5·√3·A_out`). Radial
counts `M_h` (hole inflation, per-hole), `M_i` (outer inflation), `M_s`
(shell) default from the relevant spacing; `M_s` defaults to `M_f` when
`R_out = Inf`. `M_f` must be even. Hole spheres are tagged `inner_bc`
(default `:excision`); the outer sphere `outer_bc` (default `:dirichlet`).
"""
function make_asymmetric_two_hole_ball_mortar_mesh(::Type{T}, R1::Real, R2::Real,
                            R_out::Real, d1::Real, d2::Real, M::Int;
                            L::Union{Nothing, Real} = nothing,
                            A_in::Union{Nothing, Real} = nothing,
                            A_out::Union{Nothing, Real} = nothing,
                            R_mid::Union{Nothing, Real} = nothing,
                            M_f::Union{Nothing, Int} = nothing,
                            M_h::Union{Nothing, Int} = nothing,
                            M_i::Union{Nothing, Int} = nothing,
                            M_s::Union{Nothing, Int} = nothing,
                            outer_bc::Symbol = :dirichlet,
                            inner_bc::Symbol = :excision) where {T}
    skel = _asymmetric_two_hole_ball_mortar_skeleton(T, R1, R2, R_out, d1, d2, M;
                            L, A_in, A_out, R_mid, M_f, M_h, M_i, M_s,
                            outer_bc, inner_bc)
    return _skeleton_to_mesh(skel)
end

function _asymmetric_two_hole_ball_mortar_skeleton(::Type{T}, R1::Real, R2::Real,
                            R_out::Real, d1::Real, d2::Real, M::Int;
                            L::Union{Nothing, Real} = nothing,
                            A_in::Union{Nothing, Real} = nothing,
                            A_out::Union{Nothing, Real} = nothing,
                            R_mid::Union{Nothing, Real} = nothing,
                            M_f::Union{Nothing, Int} = nothing,
                            M_h::Union{Nothing, Int} = nothing,
                            M_i::Union{Nothing, Int} = nothing,
                            M_s::Union{Nothing, Int} = nothing,
                            outer_bc::Symbol = :dirichlet,
                            inner_bc::Symbol = :excision) where {T}
    outer_tag = _bc_tag(outer_bc; outer = true)
    inner_tag = _bc_tag(inner_bc; outer = false)

    # Derive the grid-aligned geometry + cell counts (shared with the 2D disk
    # builder; `corner_factor = √3` sets the R_mid / M_i defaults).
    (; R1f, R2f, Routf, d1f, d2f, Mx, Mf, gap_cells, Lf, touching,
       n_xe, n_ye, A_inf, N, A_outf, n_t, Rmf, Mh1, Mh2, Mi, Ms) =
        _mortar_band_params(R1, R2, R_out, d1, d2, M, sqrt(3.0);
                            L, A_in, A_out, R_mid, M_f, M_h, M_i, M_s)

    z = zero(T);  o = one(T)
    Lv = T(Lf);  Av_in = T(A_inf);  Av_out = T(A_outf);  Rmv = T(Rmf)
    R1v = T(R1f);  R2v = T(R2f);  Routv = T(Routf)
    Mxv = T(Mx);  d1v = T(d1f);  d2v = T(d2f)

    # ----- patch ids -------------------------------------------------------
    holeid(h, dir) = (h - 1) * 6 + dir            # 1..12 (h=1 left, 2 right)
    nbands = touching ? (3, 3, 3) : (5, 3, 3)
    is_cube(ijk) = touching ? (ijk == (2, 2, 2)) :
                              (ijk == (2, 2, 2) || ijk == (4, 2, 2))
    fill_ids = Dict{NTuple{3, Int}, Int}()
    let p = 12
        for k in 1:nbands[3], j in 1:nbands[2], i in 1:nbands[1]
            is_cube((i, j, k)) && continue
            p += 1
            fill_ids[(i, j, k)] = p
        end
    end
    nfill = length(fill_ids)
    transid(dir) = 12 + nfill + dir               # transition frustums
    inflid(dir)  = 18 + nfill + dir               # outer inflation
    shellid(dir) = 24 + nfill + dir               # outer shell
    npatch = 30 + nfill
    patches = Vector{PatchDesc{3, T}}(undef, npatch)

    # ----- grid coordinates (physical; x offset by Mx) --------------------
    if touching
        xg = (Mxv - Av_in, d1v - Lv, d2v + Lv, Mxv + Av_in)   # cuboid = [d1−L, d2+L]
        nx = (n_xe, 2 * Mf, n_xe)
    else
        xg = (Mxv - Av_in, d1v - Lv, d1v + Lv, d2v - Lv, d2v + Lv, Mxv + Av_in)
        nx = (n_xe, Mf, gap_cells, Mf, n_xe)
    end
    yg = (-Av_in, -Lv, Lv, Av_in)                  # = zg (centred at 0)
    ny = (n_ye, Mf, n_ye)

    # ----- 1. Hole inflations (reversed radial, off-centre, per-hole) ------
    for (h, cx, Rv, Mh) in ((1, d1v, R1v, Mh1), (2, d2v, R2v, Mh2)), dir in 1:6
        patches[holeid(h, dir)] =
            PatchDesc(PatchInflation{3, T}((Mh, M, M), Int8(dir),
                                           o, z, -o, o, -o, o, Lv, Rv, (cx, z, z)))
    end
    # ----- 2. Fill boxes ---------------------------------------------------
    for ((i, j, k), p) in fill_ids
        patches[p] = PatchDesc(PatchCubic{3, T}((nx[i], ny[j], ny[k]),
                                                (xg[i],   yg[j],   yg[k]),
                                                (xg[i+1], yg[j+1], yg[k+1])))
    end
    # ----- 3. Transition frustums (box→box, inflation convention) ----------
    for dir in 1:6
        c = _box_box_frustum_corners(dir, Av_in, Av_out, (Mxv, z, z))
        verts = ntuple(v -> SVector{3, T}(c[v]), Val(8))
        @assert det(trilinear_jacobian(verts, one(T) / 2, one(T) / 2, one(T) / 2)) > z "transition frustum dir=$(dir) is inverted; increase A_out"
        patches[transid(dir)] =
            PatchDesc(PatchTrilinearHex{3, T}((n_t, N, N), c))
    end
    # ----- 4. Outer inflation + shell (origin-centred, uniform N) ----------
    for dir in 1:6
        patches[inflid(dir)] =
            PatchDesc(PatchInflation{3, T}((Mi, N, N), Int8(dir),
                                           z, o, -o, o, -o, o, Av_out, Rmv))
        patches[shellid(dir)] =
            PatchDesc(PatchShell{3, T}((Ms, N, N), Int8(dir),
                                       z, o, -o, o, -o, o, Rmv, Routv))
    end

    faces = Matrix{Vector{FaceLink}}(undef, 6, npatch)

    # ----- interval sub-rectangles (face-local, denominator N) -------------
    xb = touching ? (0, n_xe, n_xe + 2 * Mf, N) :
                    (0, n_xe, n_xe + Mf, n_xe + Mf + gap_cells,
                     n_xe + 2 * Mf + gap_cells, N)
    yb = (0, n_ye, n_ye + Mf, N)                   # = zb
    xint(i) = (xb[i], xb[i + 1], N)
    yint(j) = (yb[j], yb[j + 1], N)
    # (b,c)-ordered piece of transition face 1 (inner box face `dir`) covered
    # by fill box (i,j,k); same D₄ (b,c)-swap convention as `inflated_cube`.
    function piece_bc(dir, i, j, k)
        dir == 1 ? [yint(j), yint(k)] :            # +x: (b,c)=(y,z)
        dir == 2 ? [yint(k), yint(j)] :            # −x: (b,c)=(z,y)
        dir == 3 ? [yint(k), xint(i)] :            # +y: (b,c)=(z,x)
        dir == 4 ? [xint(i), yint(k)] :            # −y: (b,c)=(x,z)
        dir == 5 ? [xint(i), yint(j)] :            # +z: (b,c)=(x,y)
                   [yint(j), xint(i)]              # −z: (b,c)=(y,x)
    end

    # ----- 1. Hole patches: sphere boundary + within-hole tangential -------
    for h in 1:2
        base = (h - 1) * 6
        for dir in 1:6
            faces[1, base + dir] = boundary_link(inner_tag)
        end
        for (ds, fs, dn, fn) in _HOLE_INFL_TANGENTIAL
            faces[fs, base + ds] = interior_link(base + dn, fn, 0)
            faces[fn, base + dn] = interior_link(base + ds, fs, 0)
        end
    end

    # ----- cube↔fill -------------------------------------------------------
    fill_cube_links = Dict{Tuple{Int, Int}, Vector{FaceLink}}()
    if touching
        # cubes meet at the seam x = Mx; left cube +x ↔ right cube −x (o = 5).
        faces[2, holeid(1, 1)] = interior_link(holeid(2, 2), 2, 5)
        faces[2, holeid(2, 2)] = interior_link(holeid(1, 1), 2, 5)
        # ±x end faces coincident; ±y/±z faces split at the seam (x = Mx).
        HALF = Dict(:left => (0, 1, 2), :right => (1, 2, 2))
        cubefill = ((holeid(2, 1), (3, 2, 2), 1, 0, :none),
                    (holeid(1, 2), (1, 2, 2), 2, 5, :none),
                    (holeid(1, 3), (2, 3, 2), 3, 5, :left),
                    (holeid(2, 3), (2, 3, 2), 3, 5, :right),
                    (holeid(1, 4), (2, 1, 2), 4, 0, :left),
                    (holeid(2, 4), (2, 1, 2), 4, 0, :right),
                    (holeid(1, 5), (2, 2, 3), 5, 0, :left),
                    (holeid(2, 5), (2, 2, 3), 5, 0, :right),
                    (holeid(1, 6), (2, 2, 1), 6, 5, :left),
                    (holeid(2, 6), (2, 2, 1), 6, 5, :right))
        for (hp, ijk, ff, oo, split) in cubefill
            fp = fill_ids[ijk]
            if split === :none
                faces[2, hp] = nonconforming_link(fp, ff, oo)
                fill_cube_links[(fp, ff)] = nonconforming_link(hp, 2, oo)
            else
                rect = [HALF[split], (0, 1, 1)]
                faces[2, hp] = [nonconforming_sublink(fp, ff, oo; nbr_rect = rect)]
                push!(get!(() -> FaceLink[], fill_cube_links, (fp, ff)),
                      nonconforming_sublink(hp, 2, oo; self_rect = rect))
            end
        end
    else
        # gap mode: every cube face coincident with one fill box (one-hole
        # pattern, per cube). Cube h sits at fill x-index 2h.
        CUBE_OFF = ((1, 0, 0), (-1, 0, 0), (0, 1, 0),
                    (0, -1, 0), (0, 0, 1), (0, 0, -1))
        CUBE_OO  = (Int8(0), Int8(5), Int8(5), Int8(0), Int8(0), Int8(5))
        for h in 1:2
            base_ijk = (2 * h, 2, 2)
            for dir in 1:6
                ijk = base_ijk .+ CUBE_OFF[dir]
                fp  = fill_ids[ijk]
                oo  = CUBE_OO[dir]
                faces[2, holeid(h, dir)] = nonconforming_link(fp, dir, oo)
                fill_cube_links[(fp, dir)] = nonconforming_link(holeid(h, dir), 2, oo)
            end
        end
    end

    # ----- 2. Fill boxes: fill↔fill, fill↔cube, fill↔transition ------------
    CUBE_FACE_TO_DIR      = (2, 1, 4, 3, 6, 5)
    CUBE_FACE_ORIENTATION = (Int8(5), Int8(0), Int8(0), Int8(5), Int8(5), Int8(0))
    OPP = (2, 1, 4, 3, 6, 5)
    for ((i, j, k), p) in fill_ids
        idx = (i, j, k)
        for f in 1:6
            fa  = (f + 1) ÷ 2
            low = isodd(f)
            ni  = ntuple(a -> a == fa ? (low ? idx[a] - 1 : idx[a] + 1) : idx[a], 3)
            if ni[fa] < 1 || ni[fa] > nbands[fa]
                dir = CUBE_FACE_TO_DIR[f]          # big-cube boundary → transition
                oo  = CUBE_FACE_ORIENTATION[f]
                pc  = piece_bc(dir, i, j, k)
                faces[f, p] = [nonconforming_sublink(transid(dir), 1, oo; nbr_rect = pc)]
            elseif is_cube(ni)
                faces[f, p] = fill_cube_links[(p, f)]
            else
                faces[f, p] = interior_link(fill_ids[ni], OPP[f], 0)
            end
        end
    end

    # ----- 3. Transition: face 1 split ← fill, face 2 → outer inflation,
    #          faces 3–6 → neighbour transition (inflation ring wiring). -----
    dir_axis = (1, 1, 2, 2, 3, 3)
    dir_pin  = (nbands[1], 1, nbands[2], 1, nbands[3], 1)   # +x,−x,+y,−y,+z,−z
    dir_fill_face = (2, 1, 4, 3, 6, 5)
    for dir in 1:6
        tp = transid(dir)
        oo = (dir == 2 || dir == 3 || dir == 6) ? Int8(5) : Int8(0)
        ff = dir_fill_face[dir]
        fa = dir_axis[dir];  pin = dir_pin[dir]
        sub = FaceLink[]
        for ((i, j, k), p) in fill_ids
            (i, j, k)[fa] == pin || continue
            push!(sub, nonconforming_sublink(p, ff, oo; self_rect = piece_bc(dir, i, j, k)))
        end
        faces[1, tp] = sub
        faces[2, tp] = interior_link(inflid(dir), 1, 0)
        for f in 3:6
            nd, nf = _INFLATION_NEIGHBOUR[dir][f - 2]
            faces[f, tp] = interior_link(transid(nd), nf, 0)
        end
    end

    # ----- 4. Outer inflation: face 1 → transition, face 2 → shell,
    #          faces 3–6 → neighbour inflation. -----------------------------
    for dir in 1:6
        ip = inflid(dir)
        faces[1, ip] = interior_link(transid(dir), 2, 0)
        faces[2, ip] = interior_link(shellid(dir), 1, 0)
        for f in 3:6
            nd, nf = _INFLATION_NEIGHBOUR[dir][f - 2]
            faces[f, ip] = interior_link(inflid(nd), nf, 0)
        end
    end
    # ----- 5. Outer shell: face 1 → inflation, face 2 boundary, 3–6 → shell.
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
