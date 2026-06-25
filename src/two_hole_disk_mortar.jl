# ----------------------------------------------------------------------
# 2D two-hole disk mesh with a MORTAR fill — the 2D analog of
# `make_two_hole_ball_mortar_mesh`. A disk `|x| ≤ R2` with two circular
# holes of radius `R1` centred at `(±d/2, 0)`. The conforming butterfly
# bilinear-quad O-grid of `make_two_hole_disk_mesh` is replaced by a
# handful of coarse axis-aligned fill boxes coupled through non-conforming
# (split-face) mortar interfaces, decoupling the fine near-hole resolution
# `M` from a coarse far-field resolution `M_f`.
#
# Patch groups (inside → outside), 24 patches total:
#
#  1. Near field — 8 `PatchInflation` (2 holes × 4 dirs), REVERSED radial
#     (`a_lo=1` circle, `a_hi=0` square), off-centre at `(±d/2,0)`, mapping
#     each hole circle `R1` out to a square of half-side `L = d/2`. The two
#     squares touch at `x=0` (the 2:1 rectangle). Fine resolution `M`.
#
#  2. Fill — 8 `PatchCubic` boxes tiling `[-A,A]² ∖ rectangle` on the regular
#     3×3 grid `x ∈ {-A,-d,d,A}`, `y ∈ {-A,-L,L,A}` (centre cell = the
#     rectangle, removed). Coarse uniform spacing `h_f = d/M_f`.
#
#  3. Outer inflation — 4 `PatchInflation` (square `A` → circle `R_mid`).
#  4. Outer shell      — 4 `PatchShell`     (`R_mid` → `R2`, i⁰ if `R2=Inf`).
#  Groups 3–4 are the outer ring of `make_inflated_square_mesh` at tangential
#  resolution `N = 2A/h_f` (uniform), reusing its `_INFLATION_NEIGHBOUR_2D`
#  wiring and D₁ orientations.
#
# Interfaces — only square↔fill carries hanging nodes:
#  * square↔fill: the rectangle's `±x` end edges meet the `±x` fill boxes on
#    COINCIDENT edges (`M : M_f` → same-face mortar); the `±y` rectangle
#    edges meet a single coarse fill box each whose edge is the union of the
#    two holes' square edges (split at `x=0` → split-face mortar). The
#    square↔inflation D₁ orientations match `inflated_square` (`o = 0` for
#    `+x,-y`; `o = 1` for `-x,+y`).
#  * fill↔fill: regular grid → conforming.
#  * fill↔inflation: each big-square edge is the union of 3 fill-box edges →
#    a 3-way split at MATCHING resolution (uniform `h_f`) → no hanging nodes.
#  * inflation↔shell / shell↔outer-circle: conforming.
#
# As in 3D, uniform fill requires `h_f = d/M_f` to divide `L = d/2`
# (`M_f` even); `A` is snapped to the grid (`A = d + n_xe·h_f`).

# Within-hole tangential connectivity of the 4 hole-inflation patches
# (relative dir 1..4 per hole), as `(dir_self, face_self, dir_nbr, face_nbr)`;
# all D₁ orientations 0. Extracted from `_TWO_HOLE_DISK_LINKS_TOUCHING`.
const _HOLE_INFL_TANGENTIAL_2D = (
    (1, 3, 4, 4), (1, 4, 3, 3), (2, 3, 3, 4), (2, 4, 4, 3),
)

"""
    make_two_hole_disk_mortar_mesh(::Type{T}, R1, R2, d, M; kwargs...) → Mesh{2, T}

Build a quad mesh of the disk `|x| ≤ R2` with two circular holes of radius
`R1` centred at `(±d/2, 0)` — the 2D binary-excision domain and the 2D analog
of [`make_two_hole_ball_mortar_mesh`](@ref) — using a COARSE axis-aligned fill
coupled through non-conforming **mortar** interfaces instead of
`make_two_hole_disk_mesh`'s conforming butterfly O-grid.

Each hole circle is wrapped by 4 `Inflation` patches (circle → square of
half-side `L = d/2`; the squares touch at `x = 0`). The gap to the big square
`[-A,A]²` is filled by 8 coarse `Cubic` boxes (a 3×3 grid minus the central
rectangle). An outer ring of 4 `Inflation` + 4 `Shell` patches maps the big
square out through circle `R_mid` to the outer circle `R2`.

The near field uses `M` cells per hole-square edge; the fill + outer ring use
`M_f` cells per square edge (so the square↔fill resolution jump is `M : M_f`).
**`M_f` must be even** (the fill spacing `h_f = d/M_f` must resolve the
half-separation `L = d/2`). The big-square half-side `A` is snapped to the fill
grid; the only non-conforming (hanging-node) interface is square↔fill.

Geometry knobs: `A` (big-square half-side, default `2d`, requires `A > d`);
`R_mid` (inflation/shell interface, default `1.5·√2·A`, requires
`√2·A < R_mid < R2`). Radial counts `M_h` (hole inflation), `M_i` (outer
inflation), `M_s` (shell) default from the relevant spacing; `M_s` defaults to
`M_f` when `R2 = Inf` (compactified i⁰ outer boundary). Hole circles are
tagged `inner_bc` (default `:excision`); the outer circle `outer_bc` (default
`:dirichlet`).
"""
function make_two_hole_disk_mortar_mesh(::Type{T}, R1::Real, R2::Real, d::Real,
                            M::Int;
                            A::Union{Nothing, Real} = nothing,
                            R_mid::Union{Nothing, Real} = nothing,
                            M_f::Union{Nothing, Int} = nothing,
                            M_h::Union{Nothing, Int} = nothing,
                            M_i::Union{Nothing, Int} = nothing,
                            M_s::Union{Nothing, Int} = nothing,
                            outer_bc::Symbol = :dirichlet,
                            inner_bc::Symbol = :excision) where {T}
    skel = _two_hole_disk_mortar_skeleton(T, R1, R2, d, M; A, R_mid,
                                          M_f, M_h, M_i, M_s, outer_bc, inner_bc)
    return _skeleton_to_mesh(skel)
end

function _two_hole_disk_mortar_skeleton(::Type{T}, R1::Real, R2::Real, d::Real,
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
    Lf  = df / 2
    @assert R1f < Lf  "hole circle must fit in its square: R1 < d/2"

    Mf = M_f === nothing ? 2 * max(1, round(Int, M / 2)) : M_f
    @assert Mf ≥ 1
    iseven(Mf) ||
        error("make_two_hole_disk_mortar_mesh: M_f must be even (the fill " *
              "spacing d/M_f must resolve the half-separation L = d/2); got $(Mf)")

    hf = df / Mf
    Af_req = A === nothing ? 2 * df : Float64(A)
    @assert Af_req > df  "big square must contain the rectangle (A > d)"
    n_xe = max(1, round(Int, (Af_req - df) / hf))
    Af   = df + n_xe * hf
    n_xm = 2 * Mf
    n_tm = Mf
    n_te = n_xe + Mf ÷ 2
    N    = 2 * n_xe + n_xm
    @assert N == 2 * n_te + n_tm

    Rmf = R_mid === nothing ? 1.5 * sqrt(2.0) * Af : Float64(R_mid)
    @assert sqrt(2.0) * Af < Rmf  "R_mid must enclose the big-square corner (√2·A)"
    @assert isinf(R2f) || Rmf < R2f  "R_mid must be inside the outer circle R2"

    Mh = M_h === nothing ? max(1, round(Int, (Lf - R1f) / (df / M))) : M_h
    Mi = M_i === nothing ?
         max(1, round(Int, (Rmf - (1 + sqrt(2.0)) / 2 * Af) / hf)) : M_i
    Ms = M_s !== nothing ? M_s :
         isinf(R2f) ? Mf :
         max(1, round(Int, (R2f - Rmf) / hf))
    @assert Mh ≥ 1 && Mi ≥ 1 && Ms ≥ 1

    sv  = T(df / 2);  Lv = T(Lf);  Av = T(Af);  Rmv = T(Rmf)
    R1v = T(R1f);  R2v = T(R2f)
    z = zero(T);  o = one(T)

    dv = T(df)
    xg = (-Av, -dv, dv, Av)
    yg = (-Av, -Lv, Lv, Av)
    nx = (n_xe, n_xm, n_xe)
    ny = (n_te, n_tm, n_te)

    # ----- patch ids -------------------------------------------------------
    holeid(h, dir) = (h - 1) * 4 + dir               # 1..8 (h=1 left, 2 right)
    fill_ids = Dict{NTuple{2, Int}, Int}()
    let p = 8
        for j in 1:3, i in 1:3
            (i, j) == (2, 2) && continue             # centre = rectangle
            p += 1
            fill_ids[(i, j)] = p
        end
    end                                              # 9..16
    inflid(dir) = 16 + dir                           # 17..20
    shellid(dir) = 20 + dir                          # 21..24
    npatch = 24

    patches = Vector{PatchDesc{2, T}}(undef, npatch)

    # 1. Hole inflations (reversed radial, off-centre).
    for (h, cx) in enumerate((-sv, sv)), dir in 1:4
        patches[holeid(h, dir)] =
            PatchDesc(PatchInflation{2, T}((Mh, M), Int8(dir),
                                           o, z, -o, o, z, z, Lv, R1v, (cx, z)))
    end
    # 2. Fill boxes.
    for ((i, j), p) in fill_ids
        patches[p] = PatchDesc(PatchCubic{2, T}((nx[i], ny[j]),
                                                (xg[i],   yg[j]),
                                                (xg[i+1], yg[j+1])))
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
    xb = (0, n_xe, n_xe + n_xm, N)
    yb = (0, n_te, n_te + n_tm, N)
    xint(i) = (xb[i], xb[i + 1], N)
    yint(j) = (yb[j], yb[j + 1], N)
    xint_rev(i) = (N - xb[i + 1], N - xb[i], N)
    yint_rev(j) = (N - yb[j + 1], N - yb[j], N)
    # The b-interval of inflation edge 1 covered by fill box (i,j) on big-square
    # edge `dir`. The square↔inflation D₁ reversal for -x/+y flips b vs the
    # physical axis, so those directions use the reversed interval.
    function piece_b(dir, i, j)
        dir == 1 ? [yint(j)]     :                   # +x: b ↔ +y
        dir == 2 ? [yint_rev(j)] :                   # -x: b ↔ -y
        dir == 3 ? [xint_rev(i)] :                   # +y: b ↔ -x
                   [xint(i)]                         # -y: b ↔ +x
    end

    # ----- 1. Hole patches: circle boundary + within-hole tangential -------
    for h in 1:2
        base = (h - 1) * 4
        for dir in 1:4
            faces[1, base + dir] = boundary_link(inner_tag)   # circle (excision)
        end
        for (ds, fs, dn, fn) in _HOLE_INFL_TANGENTIAL_2D
            faces[fs, base + ds] = interior_link(base + dn, fn, 0)
            faces[fn, base + dn] = interior_link(base + ds, fs, 0)
        end
    end
    # Seam: left +x square edge (patch 1) ↔ right -x square edge (patch 6), o = 1.
    faces[2, holeid(1, 1)] = interior_link(holeid(2, 2), 2, 1)
    faces[2, holeid(2, 2)] = interior_link(holeid(1, 1), 2, 1)

    # ----- square↔fill: assemble both halves ------------------------------
    HALF = Dict(:left => (0, 1, 2), :right => (1, 2, 2))
    cubefill = ((holeid(2, 1), (3, 2), 1, 0, :none),   # right +x → +x fill -x edge
                (holeid(1, 2), (1, 2), 2, 1, :none),   # left  -x → -x fill +x edge
                (holeid(1, 3), (2, 3), 3, 1, :left),   # +y fill -y edge
                (holeid(2, 3), (2, 3), 3, 1, :right),
                (holeid(1, 4), (2, 1), 4, 0, :left),   # -y fill +y edge
                (holeid(2, 4), (2, 1), 4, 0, :right))
    fill_cube_links = Dict{Tuple{Int, Int}, Vector{FaceLink}}()
    for (hp, ij, ff, oo, split) in cubefill
        fp = fill_ids[ij]
        if split === :none
            faces[2, hp] = nonconforming_link(fp, ff, oo)
            fill_cube_links[(fp, ff)] = nonconforming_link(hp, 2, oo)
        else
            rect = [HALF[split]]                       # x-half (1 tangent axis)
            faces[2, hp] = [nonconforming_sublink(fp, ff, oo; nbr_rect = rect)]
            push!(get!(() -> FaceLink[], fill_cube_links, (fp, ff)),
                  nonconforming_sublink(hp, 2, oo; self_rect = rect))
        end
    end

    # ----- 2. Fill boxes: fill↔fill, fill↔rectangle, fill↔inflation --------
    CUBE_FACE_TO_DIR      = (2, 1, 4, 3)
    CUBE_FACE_ORIENTATION = (Int8(1), Int8(0), Int8(0), Int8(1))
    OPP = (2, 1, 4, 3)
    for ((i, j), p) in fill_ids
        idx = (i, j)
        for f in 1:4
            fa  = (f + 1) ÷ 2                          # axis 1,1,2,2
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
    dir_pin       = (3, 1, 3, 1)                       # boundary index for +x,-x,+y,-y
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
