# ----------------------------------------------------------------------
# 3D two-ball mesh with a MORTAR fill — a ball `|x| ≤ R2` with two
# spherical holes of radius `R1` centred at `(±d/2, 0, 0)`. Like
# `make_two_hole_ball_mesh`, but the intricate conforming trilinear-hex
# frustum O-grid that joins the two near-hole cubes to the outer
# cubed-sphere is replaced by a handful of coarse axis-aligned fill boxes
# coupled through NON-CONFORMING (split-face) mortar interfaces. This lets
# the fine near-hole resolution `M` decouple from a coarse far-field
# resolution `M_f`, and removes all curved connecting blocks.
#
# Patch groups (inside → outside), 50 patches total:
#
#  1. Near field — 12 `PatchInflation` (2 holes × 6 dirs), REVERSED radial
#     (`a_lo=1` sphere, `a_hi=0` cube), off-centre at `(±d/2,0,0)`, mapping
#     each hole sphere `R1` out to a cube of half-side `L = d/2`. The two
#     cubes touch at `x=0` (the 2:1 cuboid). Fine resolution `M`.
#
#  2. Fill — 26 `PatchCubic` boxes tiling `[-A,A]³ ∖ cuboid` on the regular
#     3×3×3 grid `x ∈ {-A,-d,d,A}`, `y,z ∈ {-A,-L,L,A}` (centre cell = the
#     cuboid, removed). Coarse uniform spacing `h_f = d/M_f`.
#
#  3. Outer inflation — 6 `PatchInflation` (cube `A` → sphere `R_mid`).
#  4. Outer shell      — 6 `PatchShell`     (`R_mid` → `R2`, i⁰ if `R2=Inf`).
#  Groups 3–4 are the outer ring of `make_inflated_cube_mesh` at tangential
#  resolution `N = 2A/h_f` (uniform), reusing its `_INFLATION_NEIGHBOUR`
#  wiring and D₄ orientations.
#
# Interfaces — only cube↔fill carries hanging nodes:
#  * cube↔fill: the cuboid's `±x` end faces meet the `±x` fill boxes on
#    COINCIDENT faces (same rectangle, `M : M_f` → same-face mortar); the
#    `±y/±z` cuboid faces meet a single coarse fill box each whose face is
#    the union of the two holes' cube faces (split at `x=0` → split-face
#    mortar). The cube↔inflation D₄ orientations match `inflated_cube`
#    (`o = 0` for `+x,-y,+z`; `o = 5` for `-x,+y,-z`).
#  * fill↔fill: regular grid → conforming.
#  * fill↔inflation: each big-cube face is the union of 9 fill-box faces →
#    a 9-way split, but at MATCHING resolution (uniform `h_f`), so no
#    hanging nodes (the split is represented with `nonconforming_sublink`).
#  * inflation↔shell / shell↔outer-sphere: conforming.
#
# Uniform fill requires `h_f = d/M_f` to divide the half-separation
# `L = d/2`, i.e. `M_f` even; the big-cube half-side `A` is snapped to the
# grid (`A = d + n_xe·h_f`) so every interval is an exact multiple of `h_f`.

# Within-hole tangential connectivity of the 6 hole-inflation patches
# (relative dir 1..6 per hole), as `(dir_self, face_self, dir_nbr, face_nbr)`;
# all D₄ orientations are 0. Extracted from the frozen
# `_TWO_HOLE_BALL_LINKS_TOUCHING` table (patches 1–6). Both directed halves
# are emitted by the builder.
const _HOLE_INFL_TANGENTIAL = (
    (1, 3, 4, 4), (1, 4, 3, 6), (1, 5, 6, 6), (1, 6, 5, 4),
    (2, 3, 6, 5), (2, 4, 5, 3), (2, 5, 4, 3), (2, 6, 3, 5),
    (3, 3, 6, 4), (3, 4, 5, 6),
    (4, 5, 6, 3), (4, 6, 5, 5),
)

"""
    make_two_hole_ball_mortar_mesh(::Type{T}, R1, R2, d, M; kwargs...) → Mesh{3, T}

Build a hex mesh of the ball `|x| ≤ R2` with two spherical holes of radius
`R1` centred at `(±d/2, 0, 0)` — the 3D binary-excision domain — using a
COARSE axis-aligned fill coupled through non-conforming **mortar**
interfaces instead of `make_two_hole_ball_mesh`'s conforming frustum O-grid.

The two hole spheres are each wrapped by 6 `Inflation` patches (sphere →
cube of half-side `L = d/2`; the cubes touch at `x = 0`). The gap to the big
cube `[-A,A]³` is filled by 26 coarse `Cubic` boxes (a 3×3×3 grid minus the
central cuboid cell). An outer ring of 6 `Inflation` + 6 `Shell` patches
maps the big cube out through sphere `R_mid` to the outer sphere `R2`.

The near field uses `M` cells per hole-cube edge; the fill + outer ring use
`M_f` cells per cube edge (so the cube↔fill resolution jump is `M : M_f`).
**`M_f` must be even** (the fill spacing `h_f = d/M_f` must resolve the
half-separation `L = d/2`). The big-cube half-side `A` is snapped to the fill
grid; the only non-conforming (hanging-node) interface is cube↔fill.

Geometry knobs: `A` (big-cube half-side, default `2d`, requires `A > d`);
`R_mid` (inflation/shell interface, default `1.5·√3·A`, requires
`√3·A < R_mid < R2`). Radial counts `M_h` (hole inflation), `M_i` (outer
inflation), `M_s` (shell) default from the relevant spacing; `M_s` defaults
to `M_f` when `R2 = Inf` (compactified i⁰ outer boundary). Hole spheres are
tagged `inner_bc` (default `:excision`); the outer sphere `outer_bc`
(default `:dirichlet`).
"""
function make_two_hole_ball_mortar_mesh(::Type{T}, R1::Real, R2::Real, d::Real,
                            M::Int;
                            A::Union{Nothing, Real} = nothing,
                            R_mid::Union{Nothing, Real} = nothing,
                            M_f::Union{Nothing, Int} = nothing,
                            M_h::Union{Nothing, Int} = nothing,
                            M_i::Union{Nothing, Int} = nothing,
                            M_s::Union{Nothing, Int} = nothing,
                            outer_bc::Symbol = :dirichlet,
                            inner_bc::Symbol = :excision) where {T}
    skel = _two_hole_ball_mortar_skeleton(T, R1, R2, d, M; A, R_mid,
                                          M_f, M_h, M_i, M_s, outer_bc, inner_bc)
    return _skeleton_to_mesh(skel)
end

function _two_hole_ball_mortar_skeleton(::Type{T}, R1::Real, R2::Real, d::Real,
                            M::Int;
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
    @assert d > 0

    df  = Float64(d)
    R1f = Float64(R1);  R2f = Float64(R2)
    Lf  = df / 2                                    # hole-cube half-side (touching)
    @assert R1f < Lf  "hole sphere must fit in its cube: R1 < d/2"

    Mf = M_f === nothing ? 2 * max(1, round(Int, M / 2)) : M_f
    @assert Mf ≥ 1
    iseven(Mf) ||
        error("make_two_hole_ball_mortar_mesh: M_f must be even (the fill " *
              "spacing d/M_f must resolve the half-separation L = d/2); got $(Mf)")

    hf = df / Mf                                    # uniform fill cell size
    Af_req = A === nothing ? 2 * df : Float64(A)
    @assert Af_req > df  "big cube must contain the cuboid (A > d)"
    n_xe = max(1, round(Int, (Af_req - df) / hf))   # x-end interval cells
    Af   = df + n_xe * hf                            # snapped big-cube half-side
    n_xm = 2 * Mf                                    # x-mid  (width 2d)
    n_tm = Mf                                        # y/z-mid (width 2L = d)
    n_te = n_xe + Mf ÷ 2                             # y/z-end (width A - L)
    N    = 2 * n_xe + n_xm                           # face tangential count
    @assert N == 2 * n_te + n_tm

    Rmf = R_mid === nothing ? 1.5 * sqrt(3.0) * Af : Float64(R_mid)
    @assert sqrt(3.0) * Af < Rmf  "R_mid must enclose the big-cube corner (√3·A)"
    @assert isinf(R2f) || Rmf < R2f  "R_mid must be inside the outer sphere R2"

    Mh = M_h === nothing ? max(1, round(Int, (Lf - R1f) / (df / M))) : M_h
    Mi = M_i === nothing ?
         max(1, round(Int, (Rmf - (1 + sqrt(3.0)) / 2 * Af) / hf)) : M_i
    Ms = M_s !== nothing ? M_s :
         isinf(R2f) ? Mf :                           # compactified: no finite extent
         max(1, round(Int, (R2f - Rmf) / hf))
    @assert Mh ≥ 1 && Mi ≥ 1 && Ms ≥ 1

    sv  = T(df / 2);  Lv = T(Lf);  Av = T(Af);  Rmv = T(Rmf)
    R1v = T(R1f);  R2v = T(R2f)
    z = zero(T);  o = one(T)

    # Grid coordinates (snapped). x split at ±d; y,z split at ±L.
    dv = T(df)
    xg = (-Av, -dv, dv, Av)
    yg = (-Av, -Lv, Lv, Av)                          # = zg
    nx = (n_xe, n_xm, n_xe)
    ny = (n_te, n_tm, n_te)                           # = nz

    # ----- patch ids -------------------------------------------------------
    holeid(h, dir) = (h - 1) * 6 + dir               # 1..12 (h=1 left, 2 right)
    fill_ids = Dict{NTuple{3, Int}, Int}()
    let p = 12
        for k in 1:3, j in 1:3, i in 1:3
            (i, j, k) == (2, 2, 2) && continue       # centre = cuboid
            p += 1
            fill_ids[(i, j, k)] = p
        end
    end                                              # 13..38
    inflid(dir) = 38 + dir                           # 39..44
    shellid(dir) = 44 + dir                          # 45..50
    npatch = 50

    patches = Vector{PatchDesc{3, T}}(undef, npatch)

    # 1. Hole inflations (reversed radial, off-centre).
    for (h, cx) in enumerate((-sv, sv)), dir in 1:6
        patches[holeid(h, dir)] =
            PatchDesc(PatchInflation{3, T}((Mh, M, M), Int8(dir),
                                           o, z, -o, o, -o, o, Lv, R1v, (cx, z, z)))
    end
    # 2. Fill boxes.
    for ((i, j, k), p) in fill_ids
        patches[p] = PatchDesc(PatchCubic{3, T}((nx[i], ny[j], ny[k]),
                                                (xg[i],   yg[j],   yg[k]),
                                                (xg[i+1], yg[j+1], yg[k+1])))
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
    xb = (0, n_xe, n_xe + n_xm, N)
    yb = (0, n_te, n_te + n_tm, N)                   # = zb
    xint(i) = (xb[i], xb[i + 1], N)
    yint(j) = (yb[j], yb[j + 1], N)                  # also z
    # The (b,c)-ordered piece of inflation face 1 covered by fill box (i,j,k)
    # on big-cube face `dir` (the cube↔inflation D₄ swap for -x,+y,-z reorders
    # the two tangent axes).
    function piece_bc(dir, i, j, k)
        dir == 1 ? [yint(j), yint(k)] :              # +x: (b,c)=(y,z)
        dir == 2 ? [yint(k), yint(j)] :              # -x: (b,c)=(z,y)
        dir == 3 ? [yint(k), xint(i)] :              # +y: (b,c)=(z,x)
        dir == 4 ? [xint(i), yint(k)] :              # -y: (b,c)=(x,z)
        dir == 5 ? [xint(i), yint(j)] :              # +z: (b,c)=(x,y)
                   [yint(j), xint(i)]                # -z: (b,c)=(y,x)
    end

    # ----- 1. Hole patches: sphere boundary + within-hole tangential -------
    for h in 1:2
        base = (h - 1) * 6
        for dir in 1:6
            faces[1, base + dir] = boundary_link(inner_tag)   # sphere (excision)
        end
        for (ds, fs, dn, fn) in _HOLE_INFL_TANGENTIAL
            faces[fs, base + ds] = interior_link(base + dn, fn, 0)
            faces[fn, base + dn] = interior_link(base + ds, fs, 0)
        end
    end
    # Seam: left +x cube face (patch 1) ↔ right -x cube face (patch 8), o = 5.
    faces[2, holeid(1, 1)] = interior_link(holeid(2, 2), 2, 5)
    faces[2, holeid(2, 2)] = interior_link(holeid(1, 1), 2, 5)

    # ----- cube↔fill: assemble both halves --------------------------------
    # (hole_patch, fill_ijk, fill_face, o, split)  split ∈ (:none,:left,:right).
    HALF = Dict(:left => (0, 1, 2), :right => (1, 2, 2))
    cubefill = ((holeid(2, 1), (3, 2, 2), 1, 0, :none),   # right +x → +x fill -x face
                (holeid(1, 2), (1, 2, 2), 2, 5, :none),   # left  -x → -x fill +x face
                (holeid(1, 3), (2, 3, 2), 3, 5, :left),   # +y fill -y face
                (holeid(2, 3), (2, 3, 2), 3, 5, :right),
                (holeid(1, 4), (2, 1, 2), 4, 0, :left),   # -y fill +y face
                (holeid(2, 4), (2, 1, 2), 4, 0, :right),
                (holeid(1, 5), (2, 2, 3), 5, 0, :left),   # +z fill -z face
                (holeid(2, 5), (2, 2, 3), 5, 0, :right),
                (holeid(1, 6), (2, 2, 1), 6, 5, :left),   # -z fill +z face
                (holeid(2, 6), (2, 2, 1), 6, 5, :right))
    fill_cube_links = Dict{Tuple{Int, Int}, Vector{FaceLink}}()
    for (hp, ijk, ff, oo, split) in cubefill
        fp = fill_ids[ijk]
        if split === :none
            faces[2, hp] = nonconforming_link(fp, ff, oo)
            fill_cube_links[(fp, ff)] = nonconforming_link(hp, 2, oo)
        else
            rect = [HALF[split], (0, 1, 1)]           # x-half, other axis full
            faces[2, hp] = [nonconforming_sublink(fp, ff, oo; nbr_rect = rect)]
            push!(get!(() -> FaceLink[], fill_cube_links, (fp, ff)),
                  nonconforming_sublink(hp, 2, oo; self_rect = rect))
        end
    end

    # ----- 2. Fill boxes: fill↔fill, fill↔cuboid, fill↔inflation -----------
    # Cube-face index `f` (−x=1,+x=2,…) → inflation `dir` (+x=1,−x=2,…) and the
    # D₄ orientation of that seam — the same convention `inflated_cube` uses
    # for its inner-cube↔inflation interfaces.
    CUBE_FACE_TO_DIR      = (2, 1, 4, 3, 6, 5)
    CUBE_FACE_ORIENTATION = (Int8(5), Int8(0), Int8(0), Int8(5), Int8(5), Int8(0))
    OPP = (2, 1, 4, 3, 6, 5)
    for ((i, j, k), p) in fill_ids
        idx = (i, j, k)
        for f in 1:6
            fa  = (f + 1) ÷ 2                          # axis 1,1,2,2,3,3
            low = isodd(f)
            ni  = ntuple(a -> a == fa ? (low ? idx[a] - 1 : idx[a] + 1) : idx[a], 3)
            if ni[fa] < 1 || ni[fa] > 3
                # big-cube boundary → outer inflation (9-way split, this piece).
                dir = CUBE_FACE_TO_DIR[f]
                oo  = CUBE_FACE_ORIENTATION[f]
                pc  = piece_bc(dir, i, j, k)
                faces[f, p] = [nonconforming_sublink(inflid(dir), 1, oo; nbr_rect = pc)]
            elseif ni == (2, 2, 2)
                faces[f, p] = fill_cube_links[(p, f)]  # cube↔fill (assembled above)
            else
                faces[f, p] = interior_link(fill_ids[ni], OPP[f], 0)
            end
        end
    end

    # ----- 3. Outer inflation: face 1 split to fill, face 2 → shell,
    #          faces 3–6 → neighbour inflation (reuse inflated_cube wiring). --
    # big-cube face `dir` is tiled by the 9 fill boxes with the matching index
    # pinned to the boundary; collect their pieces into face 1's split list.
    dir_axis  = (1, 1, 2, 2, 3, 3)                    # axis fixed by dir
    dir_low   = (false, true, false, true, false, true)  # +x,-x,+y,-y,+z,-z
    dir_fill_face = (2, 1, 4, 3, 6, 5)                # fill box face meeting inflation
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
