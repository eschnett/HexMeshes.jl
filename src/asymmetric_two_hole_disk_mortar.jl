# ----------------------------------------------------------------------
# 2D ASYMMETRIC two-hole disk mesh with a MORTAR fill — the 2D analog of
# `make_asymmetric_two_hole_ball_mortar_mesh`. A disk `|x| ≤ R_out` (centred
# at the origin) with two circular holes of DIFFERENT radii `R1, R2` at
# DIFFERENT, exact x-centres `d1, d2`. Generalises
# `make_two_hole_disk_mortar_mesh` (equal radii at `±d/2`).
#
# Same construction as the 3D ball version: `d1, d2` exact; cube (square)
# half-side `L` derived from the separation so the fill aligns; a conforming
# transition ring of near-cubic `BilinearQuad` frustums (box→box, second
# inflation ring) absorbs the midpoint offset out to the origin-centred outer
# square. See `asymmetric_two_hole_ball_mortar.jl` for the full rationale.

# Corners of a box→box "inflation-convention" frustum for direction `dir`
# (1..4 = +x,−x,+y,−y), as 4 corners (c00,c10,c11,c01) with ξ = radial (a,
# inner→outer), η = b. Inner edge (a=0) on the inner square (half-side
# `H_in`, centre `cen_in`); outer edge (a=1) on the outer square (half-side
# `H_out`, centre origin). Mirrors `PatchInflation{2}` so the quad reuses the
# inflation's local axes / wiring. Monotone ⇒ `det J > 0`.
@inline function _box_box_quad_corners(dir::Int, H_in::T, H_out::T,
                                       cen_in::NTuple{2, T}) where {T}
    z = zero(T)
    pt(a::Int, b::T) = begin
        vx, vy = _patch_direction_vec_2d(dir, b)
        H   = a == 0 ? H_in : H_out
        cen = a == 0 ? cen_in : (z, z)
        (cen[1] + H * vx, cen[2] + H * vy)
    end
    mo = -one(T);  o = one(T)
    return (pt(0, mo), pt(1, mo), pt(1, o), pt(0, o))
end

"""
    make_asymmetric_two_hole_disk_mortar_mesh(::Type{T}, R1, R2, R_out, d1, d2, M;
            kwargs...) → Mesh{2, T}

Build a quad mesh of the disk `|x| ≤ R_out` (centred at the origin) with two
circular holes of radii `R1`, `R2` centred at the exact x-positions
`(d1, 0)` and `(d2, 0)` — the asymmetric 2D binary-excision domain and the 2D
analog of [`make_asymmetric_two_hole_ball_mortar_mesh`](@ref), generalising
[`make_two_hole_disk_mortar_mesh`](@ref) to different radii and positions.

See [`make_asymmetric_two_hole_ball_mortar_mesh`](@ref) for the construction
and keyword arguments (`L`, `A_in`, `A_out`, `R_mid`, `M_f`, `M_h`, `M_i`,
`M_s`, `outer_bc`, `inner_bc`); this is the 2D analog with circles/squares.
`M_f` must be even.
"""
function make_asymmetric_two_hole_disk_mortar_mesh(::Type{T}, R1::Real, R2::Real,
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
    skel = _asymmetric_two_hole_disk_mortar_skeleton(T, R1, R2, R_out, d1, d2, M;
                            L, A_in, A_out, R_mid, M_f, M_h, M_i, M_s,
                            outer_bc, inner_bc)
    return _skeleton_to_mesh(skel)
end

function _asymmetric_two_hole_disk_mortar_skeleton(::Type{T}, R1::Real, R2::Real,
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

    # Derive the grid-aligned geometry + cell counts (shared with the 3D ball
    # builder; `corner_factor = √2` sets the R_mid / M_i defaults).
    (; R1f, R2f, Routf, d1f, d2f, Mx, Mf, gap_cells, Lf, touching,
       n_xe, n_ye, A_inf, N, A_outf, n_t, Rmf, Mh1, Mh2, Mi, Ms) =
        _mortar_band_params(R1, R2, R_out, d1, d2, M, sqrt(2.0);
                            L, A_in, A_out, R_mid, M_f, M_h, M_i, M_s)

    z = zero(T);  o = one(T)
    Lv = T(Lf);  Av_in = T(A_inf);  Av_out = T(A_outf);  Rmv = T(Rmf)
    R1v = T(R1f);  R2v = T(R2f);  Routv = T(Routf)
    Mxv = T(Mx);  d1v = T(d1f);  d2v = T(d2f)

    holeid(h, dir) = (h - 1) * 4 + dir            # 1..8
    nbands = touching ? (3, 3) : (5, 3)
    is_cube(ij) = touching ? (ij == (2, 2)) : (ij == (2, 2) || ij == (4, 2))
    fill_ids = Dict{NTuple{2, Int}, Int}()
    let p = 8
        for j in 1:nbands[2], i in 1:nbands[1]
            is_cube((i, j)) && continue
            p += 1
            fill_ids[(i, j)] = p
        end
    end
    nfill = length(fill_ids)
    transid(dir) = 8 + nfill + dir
    inflid(dir)  = 12 + nfill + dir
    shellid(dir) = 16 + nfill + dir
    npatch = 20 + nfill
    patches = Vector{PatchDesc{2, T}}(undef, npatch)

    if touching
        xg = (Mxv - Av_in, d1v - Lv, d2v + Lv, Mxv + Av_in)
        nx = (n_xe, 2 * Mf, n_xe)
    else
        xg = (Mxv - Av_in, d1v - Lv, d1v + Lv, d2v - Lv, d2v + Lv, Mxv + Av_in)
        nx = (n_xe, Mf, gap_cells, Mf, n_xe)
    end
    yg = (-Av_in, -Lv, Lv, Av_in)
    ny = (n_ye, Mf, n_ye)

    # ----- 1. Hole inflations (reversed radial, off-centre, per-hole) ------
    for (h, cx, Rv, Mh) in ((1, d1v, R1v, Mh1), (2, d2v, R2v, Mh2)), dir in 1:4
        patches[holeid(h, dir)] =
            PatchDesc(PatchInflation{2, T}((Mh, M), Int8(dir),
                                           o, z, -o, o, z, z, Lv, Rv, (cx, z)))
    end
    # ----- 2. Fill boxes ---------------------------------------------------
    for ((i, j), p) in fill_ids
        patches[p] = PatchDesc(PatchCubic{2, T}((nx[i], ny[j]),
                                                (xg[i],   yg[j]),
                                                (xg[i+1], yg[j+1])))
    end
    # ----- 3. Transition frustums (box→box, inflation convention) ----------
    for dir in 1:4
        c = _box_box_quad_corners(dir, Av_in, Av_out, (Mxv, z))
        verts = ntuple(v -> SVector{2, T}(c[v]), Val(4))
        @assert det(bilinear_jacobian(verts, one(T) / 2, one(T) / 2)) > z "transition quad dir=$(dir) is inverted; increase A_out"
        patches[transid(dir)] = PatchDesc(PatchBilinearQuad{2, T}((n_t, N), c))
    end
    # ----- 4. Outer inflation + shell (origin-centred, uniform N) ----------
    for dir in 1:4
        patches[inflid(dir)] =
            PatchDesc(PatchInflation{2, T}((Mi, N), Int8(dir),
                                           z, o, -o, o, z, z, Av_out, Rmv))
        patches[shellid(dir)] =
            PatchDesc(PatchShell{2, T}((Ms, N), Int8(dir),
                                       z, o, -o, o, z, z, Rmv, Routv))
    end

    faces = Matrix{Vector{FaceLink}}(undef, 4, npatch)

    xb = touching ? (0, n_xe, n_xe + 2 * Mf, N) :
                    (0, n_xe, n_xe + Mf, n_xe + Mf + gap_cells,
                     n_xe + 2 * Mf + gap_cells, N)
    yb = (0, n_ye, n_ye + Mf, N)
    xint(i) = (xb[i], xb[i + 1], N)
    yint(j) = (yb[j], yb[j + 1], N)
    xint_rev(i) = (N - xb[i + 1], N - xb[i], N)
    yint_rev(j) = (N - yb[j + 1], N - yb[j], N)
    # b-interval of transition edge 1 (inner-square edge `dir`) covered by fill
    # box (i,j); the D₁ reversal for −x/+y flips b vs the physical axis.
    function piece_b(dir, i, j)
        dir == 1 ? [yint(j)]     :                 # +x: b ↔ +y
        dir == 2 ? [yint_rev(j)] :                 # −x: b ↔ −y
        dir == 3 ? [xint_rev(i)] :                 # +y: b ↔ −x
                   [xint(i)]                       # −y: b ↔ +x
    end

    # ----- 1. Hole patches: circle boundary + within-hole tangential -------
    for h in 1:2
        base = (h - 1) * 4
        for dir in 1:4
            faces[1, base + dir] = boundary_link(inner_tag)
        end
        for (ds, fs, dn, fn) in _HOLE_INFL_TANGENTIAL_2D
            faces[fs, base + ds] = interior_link(base + dn, fn, 0)
            faces[fn, base + dn] = interior_link(base + ds, fs, 0)
        end
    end

    # ----- square↔fill -----------------------------------------------------
    fill_cube_links = Dict{Tuple{Int, Int}, Vector{FaceLink}}()
    if touching
        faces[2, holeid(1, 1)] = interior_link(holeid(2, 2), 2, 1)
        faces[2, holeid(2, 2)] = interior_link(holeid(1, 1), 2, 1)
        HALF = Dict(:left => (0, 1, 2), :right => (1, 2, 2))
        cubefill = ((holeid(2, 1), (3, 2), 1, 0, :none),
                    (holeid(1, 2), (1, 2), 2, 1, :none),
                    (holeid(1, 3), (2, 3), 3, 1, :left),
                    (holeid(2, 3), (2, 3), 3, 1, :right),
                    (holeid(1, 4), (2, 1), 4, 0, :left),
                    (holeid(2, 4), (2, 1), 4, 0, :right))
        for (hp, ij, ff, oo, split) in cubefill
            fp = fill_ids[ij]
            if split === :none
                faces[2, hp] = nonconforming_link(fp, ff, oo)
                fill_cube_links[(fp, ff)] = nonconforming_link(hp, 2, oo)
            else
                rect = [HALF[split]]
                faces[2, hp] = [nonconforming_sublink(fp, ff, oo; nbr_rect = rect)]
                push!(get!(() -> FaceLink[], fill_cube_links, (fp, ff)),
                      nonconforming_sublink(hp, 2, oo; self_rect = rect))
            end
        end
    else
        CUBE_OFF = ((1, 0), (-1, 0), (0, 1), (0, -1))
        CUBE_OO  = (Int8(0), Int8(1), Int8(1), Int8(0))
        for h in 1:2
            base_ij = (2 * h, 2)
            for dir in 1:4
                ij = base_ij .+ CUBE_OFF[dir]
                fp = fill_ids[ij]
                oo = CUBE_OO[dir]
                faces[2, holeid(h, dir)] = nonconforming_link(fp, dir, oo)
                fill_cube_links[(fp, dir)] = nonconforming_link(holeid(h, dir), 2, oo)
            end
        end
    end

    # ----- 2. Fill boxes: fill↔fill, fill↔square, fill↔transition ----------
    CUBE_FACE_TO_DIR      = (2, 1, 4, 3)
    CUBE_FACE_ORIENTATION = (Int8(1), Int8(0), Int8(0), Int8(1))
    OPP = (2, 1, 4, 3)
    for ((i, j), p) in fill_ids
        idx = (i, j)
        for f in 1:4
            fa  = (f + 1) ÷ 2
            low = isodd(f)
            ni  = ntuple(a -> a == fa ? (low ? idx[a] - 1 : idx[a] + 1) : idx[a], 2)
            if ni[fa] < 1 || ni[fa] > nbands[fa]
                dir = CUBE_FACE_TO_DIR[f]
                oo  = CUBE_FACE_ORIENTATION[f]
                pc  = piece_b(dir, i, j)
                faces[f, p] = [nonconforming_sublink(transid(dir), 1, oo; nbr_rect = pc)]
            elseif is_cube(ni)
                faces[f, p] = fill_cube_links[(p, f)]
            else
                faces[f, p] = interior_link(fill_ids[ni], OPP[f], 0)
            end
        end
    end

    # ----- 3. Transition: edge 1 split ← fill, edge 2 → outer inflation,
    #          edges 3–4 → neighbour transition. ---------------------------
    dir_axis      = (1, 1, 2, 2)
    dir_pin       = (nbands[1], 1, nbands[2], 1)
    dir_fill_face = (2, 1, 4, 3)
    for dir in 1:4
        tp = transid(dir)
        oo = (dir == 2 || dir == 3) ? Int8(1) : Int8(0)
        ff = dir_fill_face[dir]
        fa = dir_axis[dir];  pin = dir_pin[dir]
        sub = FaceLink[]
        for ((i, j), p) in fill_ids
            (i, j)[fa] == pin || continue
            push!(sub, nonconforming_sublink(p, ff, oo; self_rect = piece_b(dir, i, j)))
        end
        faces[1, tp] = sub
        faces[2, tp] = interior_link(inflid(dir), 1, 0)
        for f in 3:4
            nd, nf = _INFLATION_NEIGHBOUR_2D[dir][f - 2]
            faces[f, tp] = interior_link(transid(nd), nf, 0)
        end
    end

    # ----- 4. Outer inflation: edge 1 → transition, edge 2 → shell, 3–4 → infl.
    for dir in 1:4
        ip = inflid(dir)
        faces[1, ip] = interior_link(transid(dir), 2, 0)
        faces[2, ip] = interior_link(shellid(dir), 1, 0)
        for f in 3:4
            nd, nf = _INFLATION_NEIGHBOUR_2D[dir][f - 2]
            faces[f, ip] = interior_link(inflid(nd), nf, 0)
        end
    end
    # ----- 5. Outer shell: edge 1 → inflation, edge 2 boundary, 3–4 → shell.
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
