# ----------------------------------------------------------------------
# Skeleton-based mesh construction for `Mesh{D, T}` with `D ∈ {2, 3}`.
#
# Two-stage build:
#
# Stage 1 — caller assembles a `SkeletonMesh{D, T}` carrying
#   * a list of patches as `Vector{PatchDesc{D, T}}`, and
#   * an inter-patch face-connectivity table `Matrix{FaceLink}` of
#     shape `(2D, n_patches)` saying which patch face borders which
#     (or is on the domain boundary).
#   No floating-point coordinates appear at this stage; everything is
#   combinatorial.
#
# Stage 2 — `_skeleton_to_mesh(skel)` walks the skeleton, enumerates
#   per-patch vertices as integer tuples `(p, idx...)`, unifies
#   face-shared ids via union-find, assigns dense canonical ids,
#   evaluates the per-patch parametric maps to produce coordinates,
#   and builds the per-element neighbour / orientation / patch-info
#   tables. Returns a fully-formed `Mesh{D, T}` with all four patch
#   fields populated.
#
# Integer-only dedup at stage 2 eliminates the ULP-difference problems
# the earlier `Dict{NTuple{D, T}, Int}`-based dedup had for non-power-
# of-2 divisions.
#
# `SkeletonMesh{D, T}` and `FaceLink` are internal-only build-time
# scaffolding; they are not exported from the package. The
# `D = 1` case (uniform line meshes) doesn't go through the skeleton —
# `make_uniform_line_mesh` populates the mesh fields directly.

# ----- Direction-dependent unit-ish vectors --------------------------
#
# Used by Inflation and Shell patch parametric maps. The b/c-flip
# pattern for the `-x` / `+y` / `-z` directions is the right-handed-
# frame swap that makes the local `(a, b, c)` frame have `det J > 0`
# in physical space everywhere. Divided by `Q = √(1 + b² + c²)` this
# gives the unit radial direction from origin out to the patch face.

"""
    _patch_direction_vec_2d(dir::Integer, b) → (vx, vy)

Direction-dependent unit-ish vector for 2D inflation / shell patches.

    +x:  v = ( 1,  b)              −x:  v = (-1, -b)
    +y:  v = (-b,  1)              −y:  v = ( b, -1)
"""
@inline function _patch_direction_vec_2d(dir::Integer, b::T) where {T<:Real}
    o = one(T)
    if     dir == 1;  return ( o,  b)
    elseif dir == 2;  return (-o, -b)
    elseif dir == 3;  return (-b,  o)
    else              return ( b, -o)
    end
end

"""
    _patch_direction_vec_2d_and_derivs(dir::Integer, b) → (vx, vy, dvx_db, dvy_db)

`_patch_direction_vec_2d` plus the constant partials `∂v/∂b`. Used by
the analytic-Jacobian path in `make_geometry` for `Mesh{2}` curvilinear
patches.
"""
@inline function _patch_direction_vec_2d_and_derivs(dir::Integer, b::T) where {T<:Real}
    z = zero(T); o = one(T)
    if     dir == 1;  return ( o,  b,    z,  o)    # +x:  v = ( 1,  b), dv/db = (0,  1)
    elseif dir == 2;  return (-o, -b,    z, -o)    # −x:  v = (-1, -b), dv/db = (0, -1)
    elseif dir == 3;  return (-b,  o,   -o,  z)    # +y:  v = (-b,  1), dv/db = (-1, 0)
    else              return ( b, -o,    o,  z)    # −y:  v = ( b, -1), dv/db = (1,  0)
    end
end

"""
    _patch_direction_vec(dir::Integer, b, c) → (vx, vy, vz)

Direction-dependent unit-ish vector for 3D inflation / shell patches.

    +x:  v = ( 1,  b,  c)            -x:  v = (-1,  c,  b)
    +y:  v = ( c,  1,  b)            -y:  v = ( b, -1,  c)
    +z:  v = ( b,  c,  1)            -z:  v = ( c,  b, -1)
"""
@inline function _patch_direction_vec(dir::Integer, b::T, c::T) where {T<:Real}
    o = one(T)
    if     dir == 1;  return ( o,  b,  c)
    elseif dir == 2;  return (-o,  c,  b)
    elseif dir == 3;  return ( c,  o,  b)
    elseif dir == 4;  return ( b, -o,  c)
    elseif dir == 5;  return ( b,  c,  o)
    else              return ( c,  b, -o)
    end
end

"""
    _patch_direction_vec_and_derivs(dir::Integer, b, c)
        → (vx, vy, vz, dvx_db, dvy_db, dvz_db, dvx_dc, dvy_dc, dvz_dc)

`_patch_direction_vec` plus the constant partials `∂v/∂b`, `∂v/∂c`.
Used by the analytic-Jacobian path in `make_geometry` for `Mesh{3}`
curvilinear patches.
"""
@inline function _patch_direction_vec_and_derivs(dir::Integer, b::T, c::T) where {T<:Real}
    z = zero(T); o = one(T)
    if     dir == 1;  return ( o,  b,  c,    z,  o,  z,    z,  z,  o)    # +x
    elseif dir == 2;  return (-o,  c,  b,    z,  z,  o,    z,  o,  z)    # −x
    elseif dir == 3;  return ( c,  o,  b,    z,  z,  o,    o,  z,  z)    # +y
    elseif dir == 4;  return ( b, -o,  c,    o,  z,  z,    z,  z,  o)    # −y
    elseif dir == 5;  return ( b,  c,  o,    o,  z,  z,    z,  o,  z)    # +z
    else              return ( c,  b, -o,    z,  o,  z,    o,  z,  z)    # −z
    end
end

# ----- Per-patch vertex parametric map -------------------------------

"""
    _patch_vertex_position(pd::PatchDesc{D, T}, idx::NTuple{D, Integer})
        → NTuple{D, T}

Family-dispatched coordinate map: given a `PatchDesc` and the 0-indexed
integer vertex coordinates `(idx[1], …, idx[D])` of the patch's
structured grid (`idx[d] ∈ 0..dims(pd)[d]`), return the physical
Cartesian position.

Dispatches on `pd.kind`:

* `Cubic` — affine `[x_lo, x_hi]^D` (any D).
* `Wedge` — radial linear-r wedge, `r(a) = R1·(R2/R1)^a` (D = 2, 3).
* `Inflation` — radial bridge to inner sphere, `f(a) = (1−a)·L + a·R1/Q` (D = 2, 3).
* `Shell` — spherical/annular shell, `f(a) = ((1−a)·R1 + a·R2)/Q` (D = 2, 3).
"""
function _patch_vertex_position(pd::PatchDesc{D, T},
                                  idx::NTuple{D, <:Integer}) where {D, T}
    k = pd.kind
    if k === Cubic
        return _vert_cubic(pd.cubic, idx)
    elseif k === Wedge
        return _vert_wedge(pd.wedge, idx)
    elseif k === Inflation
        return _vert_inflation(pd.inflation, idx)
    elseif k === Shell
        return _vert_shell(pd.shell, idx)
    elseif k === WarpedCubic
        return _vert_warped_cubic(pd.warped_cubic, idx)
    elseif k === BilinearQuad
        return _vert_bilinear_quad(pd.bilinear_quad, idx)
    else  # TrilinearHex
        return _vert_trilinear_hex(pd.trilinear_hex, idx)
    end
end

# BilinearQuad — D = 2. Bilinear interpolation of the four corners at the
# 0-indexed grid vertex (idx[1], idx[2]) ∈ 0..dims.
@inline function _vert_bilinear_quad(q::PatchBilinearQuad{2, T},
                                      idx::NTuple{2, <:Integer}) where {T}
    ξ = T(idx[1]) / T(q.dims[1])
    η = T(idx[2]) / T(q.dims[2])
    c00, c10, c11, c01 = q.corners
    w00 = (one(T) - ξ) * (one(T) - η)
    w10 = ξ * (one(T) - η)
    w11 = ξ * η
    w01 = (one(T) - ξ) * η
    return (w00 * c00[1] + w10 * c10[1] + w11 * c11[1] + w01 * c01[1],
            w00 * c00[2] + w10 * c10[2] + w11 * c11[2] + w01 * c01[2])
end

# TrilinearHex — D = 3. Trilinear interpolation of the eight Gmsh-ordered
# corners at the 0-indexed grid vertex (idx[1], idx[2], idx[3]) ∈ 0..dims.
# Same corner order / weights as `trilinear_shape`, so vertex positions agree
# with the `trilinear_map` element path.
@inline function _vert_trilinear_hex(h::PatchTrilinearHex{3, T},
                                      idx::NTuple{3, <:Integer}) where {T}
    ξ = T(idx[1]) / T(h.dims[1])
    η = T(idx[2]) / T(h.dims[2])
    ζ = T(idx[3]) / T(h.dims[3])
    omξ = one(T) - ξ;  omη = one(T) - η;  omζ = one(T) - ζ
    w = (omξ * omη * omζ, ξ * omη * omζ, ξ * η * omζ, omξ * η * omζ,
         omξ * omη * ζ,   ξ * omη * ζ,   ξ * η * ζ,   omξ * η * ζ)
    c = h.corners
    return ntuple(Val(3)) do ax
        s = zero(T)
        @inbounds for v in 1:8
            s += w[v] * c[v][ax]
        end
        return s
    end
end

# WarpedCubic — works for any D. The 0-indexed `idx` lands at the
# grid corner; we evaluate the sinusoidal warp at that reference point.
@inline function _vert_warped_cubic(wc::PatchWarpedCubic{D, T},
                                      idx::NTuple{D, <:Integer}) where {D, T}
    ξ = ntuple(Val(D)) do d
        s = T(idx[d]) / T(wc.dims[d])
        return wc.x_lo[d] + (wc.x_hi[d] - wc.x_lo[d]) * s
    end
    return _warp_apply(wc, ξ)
end

# Pure function `ξ → x` implementing the warp. Made polymorphic so
# ForwardDiff.Dual flows through cleanly when computing the Jacobian.
@inline function _warp_apply(wc::PatchWarpedCubic{D, T},
                               ξ::NTuple{D, S}) where {D, T, S}
    A = wc.amplitude
    if wc.warp_kind === :diagonal
        return ntuple(Val(D)) do a
            L_a = wc.x_hi[a] - wc.x_lo[a]
            ϕ_a = 2 * pi * (ξ[a] - wc.x_lo[a]) / L_a
            return ξ[a] + A * sin(ϕ_a)
        end
    else
        # :coupled — cross-coupled axes.
        return ntuple(Val(D)) do a
            b = mod1(a + 1, D)
            L_a = wc.x_hi[a] - wc.x_lo[a]
            L_b = wc.x_hi[b] - wc.x_lo[b]
            ϕ_a = 2 * pi * (ξ[a] - wc.x_lo[a]) / L_a
            ϕ_b = 2 * pi * (ξ[b] - wc.x_lo[b]) / L_b
            return ξ[a] + A * sin(ϕ_a) * cos(ϕ_b)
        end
    end
end

# Cubic — works for any D.
@inline function _vert_cubic(c::PatchCubic{D, T},
                              idx::NTuple{D, <:Integer}) where {D, T}
    ntuple(Val(D)) do d
        ξ = T(idx[d]) / T(c.dims[d])
        return c.x_lo[d] + (c.x_hi[d] - c.x_lo[d]) * ξ
    end
end

# Wedge — D = 2 and 3.
@inline function _vert_wedge(w::PatchWedge{2, T},
                              idx::NTuple{2, <:Integer}) where {T}
    a = w.a_lo + (w.a_hi - w.a_lo) * (T(idx[1]) / T(w.dims[1]))
    b = w.b_lo + (w.b_hi - w.b_lo) * (T(idx[2]) / T(w.dims[2]))
    r = w.R1 * (w.R2 / w.R1)^a
    dir = w.dir
    if     dir == Int8(1);  return ( r,  b * r)
    elseif dir == Int8(2);  return (-r,  b * r)
    elseif dir == Int8(3);  return (b * r,  r)
    else                    return (b * r, -r)
    end
end

@inline function _vert_wedge(w::PatchWedge{3, T},
                              idx::NTuple{3, <:Integer}) where {T}
    a = w.a_lo + (w.a_hi - w.a_lo) * (T(idx[1]) / T(w.dims[1]))
    b = w.b_lo + (w.b_hi - w.b_lo) * (T(idx[2]) / T(w.dims[2]))
    c = w.c_lo + (w.c_hi - w.c_lo) * (T(idx[3]) / T(w.dims[3]))
    r = w.R1 * (w.R2 / w.R1)^a
    dir = w.dir
    if     dir == Int8(1);  return ( r,    b * r, c * r)
    elseif dir == Int8(2);  return (-r,    b * r, c * r)
    elseif dir == Int8(3);  return (b * r,  r,    c * r)
    elseif dir == Int8(4);  return (b * r, -r,    c * r)
    elseif dir == Int8(5);  return (b * r, c * r,  r)
    else                    return (b * r, c * r, -r)
    end
end

# Inflation — D = 2 and 3.
@inline function _vert_inflation(i::PatchInflation{2, T},
                                   idx::NTuple{2, <:Integer}) where {T}
    a = i.a_lo + (i.a_hi - i.a_lo) * (T(idx[1]) / T(i.dims[1]))
    b = i.b_lo + (i.b_hi - i.b_lo) * (T(idx[2]) / T(i.dims[2]))
    Q = sqrt(one(T) + b * b)
    vx, vy = _patch_direction_vec_2d(i.dir, b)
    f = (one(T) - a) * i.L + a * i.R1 / Q
    return (i.center[1] + f * vx, i.center[2] + f * vy)
end

@inline function _vert_inflation(i::PatchInflation{3, T},
                                   idx::NTuple{3, <:Integer}) where {T}
    a = i.a_lo + (i.a_hi - i.a_lo) * (T(idx[1]) / T(i.dims[1]))
    b = i.b_lo + (i.b_hi - i.b_lo) * (T(idx[2]) / T(i.dims[2]))
    c = i.c_lo + (i.c_hi - i.c_lo) * (T(idx[3]) / T(i.dims[3]))
    Q = sqrt(one(T) + b * b + c * c)
    vx, vy, vz = _patch_direction_vec(i.dir, b, c)
    f = (one(T) - a) * i.L + a * i.R1 / Q
    return (i.center[1] + f * vx, i.center[2] + f * vy, i.center[3] + f * vz)
end

# Shell — D = 2 and 3.
@inline function _vert_shell(s::PatchShell{2, T},
                               idx::NTuple{2, <:Integer}) where {T}
    a = s.a_lo + (s.a_hi - s.a_lo) * (T(idx[1]) / T(s.dims[1]))
    b = s.b_lo + (s.b_hi - s.b_lo) * (T(idx[2]) / T(s.dims[2]))
    Q = sqrt(one(T) + b * b)
    vx, vy = _patch_direction_vec_2d(s.dir, b)
    r, _ = _shell_radius(s.R1, s.R2, a)
    f = r / Q
    return (f * vx, f * vy)
end

@inline function _vert_shell(s::PatchShell{3, T},
                               idx::NTuple{3, <:Integer}) where {T}
    a = s.a_lo + (s.a_hi - s.a_lo) * (T(idx[1]) / T(s.dims[1]))
    b = s.b_lo + (s.b_hi - s.b_lo) * (T(idx[2]) / T(s.dims[2]))
    c = s.c_lo + (s.c_hi - s.c_lo) * (T(idx[3]) / T(s.dims[3]))
    Q = sqrt(one(T) + b * b + c * c)
    vx, vy, vz = _patch_direction_vec(s.dir, b, c)
    r, _ = _shell_radius(s.R1, s.R2, a)
    f = r / Q
    return (f * vx, f * vy, f * vz)
end

# ----- Internal skeleton types ---------------------------------------

# `FaceLink` describes one entry in a skeleton's `(2D, n_patches)`
# face-connectivity table. Four flavours selected by `kind`:
#   * `InteriorLink`  — neighbouring patch face at *equal* tangent
#                        resolution; vertices on the seam are
#                        *deduplicated* with the neighbour.
#   * `BoundaryLink`  — domain boundary; tagged with `boundary_tag`.
#   * `PeriodicLink`  — topological link to (neigh_patch, neigh_face)
#                        *without* vertex deduplication. Used to wire
#                        opposite faces of a single patch into a torus
#                        topology while keeping the two sides at their
#                        physical (distinct) coordinates. From the
#                        kernel's perspective a periodic face is
#                        indistinguishable from an interior face
#                        (`bdry == 0`, `neighbour` points across the
#                        seam).
#   * `NonConformingLink` — neighbouring patch face at a *different*
#                        tangent resolution (arbitrary p:q). Only the
#                        vertices that coincide at common rational
#                        tangent fractions are deduplicated; the rest are
#                        hanging nodes. The element faces overlap via a
#                        `MortarTable` and the face is flagged
#                        `neighbour < 0`. An `InteriorLink` is the special
#                        case of a `NonConformingLink` with equal
#                        resolution and identity/flip orientation; the
#                        builder may down-convert to the dense conforming
#                        path when it detects this.
@enum FaceLinkKind::Int8 begin
    InteriorLink      = 1
    BoundaryLink      = 2
    PeriodicLink      = 3
    NonConformingLink = 4
end

struct FaceLink
    kind         :: FaceLinkKind
    neigh_patch  :: Int
    neigh_face   :: Int
    orientation  :: Int8
    boundary_tag :: Int8
    # Sub-rectangles for *multi-neighbour* (split) faces. Each is one
    # `(lo, hi, den)` per tangent axis (reduced integer fractions, `den>0`);
    # an EMPTY vector means "the whole face". `self_rect` is the portion of
    # THIS face the link covers; `nbr_rect` is the portion of the NEIGHBOUR
    # face it maps onto (in the neighbour's tangent-axis order). Under the
    # aligned full-to-sub rule at least one side is always full (empty).
    # Ordinary single-neighbour links leave both empty.
    self_rect    :: Vector{NTuple{3, Int}}
    nbr_rect     :: Vector{NTuple{3, Int}}
end

# A face's connectivity is a *list* of `FaceLink`s (one per neighbour). The
# `*_link` constructors build the common single-link list directly, so a
# builder writes `faces[f, p] = interior_link(...)` unchanged. A face split
# among several neighbours is assembled from `nonconforming_sublink` pieces:
# `faces[f, p] = [nonconforming_sublink(...), nonconforming_sublink(...)]`.
interior_link(np::Integer, nf::Integer, o::Integer) =
    [FaceLink(InteriorLink, Int(np), Int(nf), Int8(o), Int8(0),
              NTuple{3, Int}[], NTuple{3, Int}[])]
boundary_link(tag::Integer) =
    [FaceLink(BoundaryLink, 0, 0, Int8(0), Int8(tag),
              NTuple{3, Int}[], NTuple{3, Int}[])]
periodic_link(np::Integer, nf::Integer, o::Integer) =
    [FaceLink(PeriodicLink, Int(np), Int(nf), Int8(o), Int8(0),
              NTuple{3, Int}[], NTuple{3, Int}[])]
nonconforming_link(np::Integer, nf::Integer, o::Integer) =
    [FaceLink(NonConformingLink, Int(np), Int(nf), Int8(o), Int8(0),
              NTuple{3, Int}[], NTuple{3, Int}[])]

# One sub-link of a face that touches several neighbours: it covers
# `self_rect` of this face and maps onto `nbr_rect` of the neighbour face
# (one `(lo, hi, den)` per tangent axis; an empty side means "whole face").
# Returns a scalar `FaceLink`; collect several into the face's link list.
nonconforming_sublink(np::Integer, nf::Integer, o::Integer;
                      self_rect::Vector{NTuple{3, Int}} = NTuple{3, Int}[],
                      nbr_rect::Vector{NTuple{3, Int}} = NTuple{3, Int}[]) =
    FaceLink(NonConformingLink, Int(np), Int(nf), Int8(o), Int8(0),
             self_rect, nbr_rect)

# Map a boundary-condition `Symbol` to its `bdry` tag value. Shared by every
# shell / inflation / excision builder so the symbol→tag convention lives in
# one place:
#   :dirichlet (outer face) → 1
#   :dirichlet (inner face) → 2  — distinct from outer so kernels can later
#       distinguish them; both fire the existing `1 ≤ tag ≤ 6` Dirichlet branch.
#   :sommerfeld → 7
#   :excision (alias :outflow) → 8
# `outer` selects the inner/outer Dirichlet tag; builders with only an outer
# boundary (the inflated-* meshes) pass `outer = true`.
@inline function _bc_tag(bc::Symbol; outer::Bool)
    if bc === :dirichlet
        return outer ? Int8(1) : Int8(2)
    elseif bc === :sommerfeld
        return Int8(7)
    elseif bc === :excision || bc === :outflow
        return Int8(8)
    else
        error("_bc_tag: bc must be :dirichlet, :sommerfeld, " *
              ":excision (or :outflow); got $(repr(bc))")
    end
end

"""
    SkeletonMesh{D, T}

Internal build-time skeleton: a list of patches plus their inter-patch
face connectivity. Pass to `_skeleton_to_mesh(skel)` to instantiate the
full `Mesh{D, T}`.
"""
struct SkeletonMesh{D, T}
    patches :: Vector{PatchDesc{D, T}}
    # One *list* of links per `(face, patch)` slot, shape `(2D, n_patches)`.
    # The common case is a single-element list (one neighbour / boundary /
    # periodic link); a face split among several neighbour blocks holds one
    # `nonconforming_sublink` per neighbour. An empty list is a face with no
    # link (treated as unset).
    faces   :: Matrix{Vector{FaceLink}}    # shape (2D, n_patches)
end

# ----- Face / orientation helpers ------------------------------------

# Fixed axis for face f ∈ 1..2D — the axis along which f's normal
# points. f = 1, 2 → axis 1; f = 3, 4 → axis 2; f = 5, 6 → axis 3.
@inline _fixed_axis(f::Integer) = ((f - 1) ÷ 2) + 1

# Whether face f is the "low" end of its axis (odd) or the "high" end (even).
@inline _is_low_face(f::Integer) = isodd(f)

# Tangent-axis dimension counts for face f given a patch's dims tuple.
# Returns NTuple{D-1, Int}: dims with the fixed axis removed, preserving
# order.
@inline function _face_tangent_dims(f::Integer, d::NTuple{D, Int}) where {D}
    fa = _fixed_axis(f)
    ntuple(t -> d[t < fa ? t : t + 1], Val(D - 1))
end

# Map face f + 0-indexed tangent coords → full 0-indexed patch-vertex
# index NTuple{D, Int}.
@inline function _face_vert_to_idx(f::Integer,
                                     tangent::NTuple{Dm1, <:Integer},
                                     d::NTuple{D, Int}) where {D, Dm1}
    fa = _fixed_axis(f)
    fixed_val = _is_low_face(f) ? 0 : d[fa]
    ntuple(Val(D)) do ax
        if ax == fa
            fixed_val
        elseif ax < fa
            Int(tangent[ax])
        else
            Int(tangent[ax - 1])
        end
    end
end

# Same, for 1-indexed face cells.
@inline function _face_cell_to_idx(f::Integer,
                                     tangent::NTuple{Dm1, <:Integer},
                                     d::NTuple{D, Int}) where {D, Dm1}
    fa = _fixed_axis(f)
    fixed_val = _is_low_face(f) ? 1 : d[fa]
    ntuple(Val(D)) do ax
        if ax == fa
            fixed_val
        elseif ax < fa
            Int(tangent[ax])
        else
            Int(tangent[ax - 1])
        end
    end
end

# Inverse: 1-indexed element coords → tangent-axis coords on face f.
@inline function _face_cell_to_tangent(f::Integer,
                                         idx::NTuple{D, <:Integer}) where {D}
    fa = _fixed_axis(f)
    ntuple(t -> Int(idx[t < fa ? t : t + 1]), Val(D - 1))
end

# Opposite face along the same axis: 1↔2, 3↔4, 5↔6. As an Int8 tuple
# of length 2D — looked up by face index `f`.
@inline _opposite_face(::Val{D}) where {D} =
    ntuple(f -> Int8(isodd(f) ? f + 1 : f - 1), Val(2 * D))

"""
    OrientationGroup{D}

Type-only marker for the face-orientation group of `Mesh{D}` meshes:

* `OrientationGroup{2}` — D₁ (dihedral group of order 2). Two
  elements `o ∈ {0, 1}` (identity, reversal). Acts on a 1-D face
  segment via [`_neigh_p_vertex`](@ref) / [`_neigh_p_cell`](@ref).
* `OrientationGroup{3}` — D₄ (dihedral group of order 8). Eight
  elements `o ∈ 0..7`. Acts on a 2-D face quad via
  [`_neigh_pq_vertex`](@ref) / [`_neigh_pq_cell`](@ref).

Group elements are passed as `Int8` integers throughout the codebase;
this type is purely a documentation / dispatch anchor. The D-generic
dispatchers `_neigh_tangent_vertex` / `_neigh_tangent_cell` route
through the appropriate single-tangent / two-tangent helper based on
the tangent tuple's arity (which is `D − 1`).
"""
struct OrientationGroup{D} end

"""
    n_orientations(::OrientationGroup{D}) → Int

Cardinality of the orientation group: 2 for D = 2 (D₁), 8 for D = 3 (D₄).
"""
@inline n_orientations(::OrientationGroup{2}) = 2
@inline n_orientations(::OrientationGroup{3}) = 8

# Orientation transform on tangent-axis coords. Dispatches on the
# tangent dimensionality D - 1:
#   D = 2: 1 tangent → D₁ group (o ∈ 0..1).
#   D = 3: 2 tangents → D₄ group (o ∈ 0..7).

"""
    _neigh_p_vertex(o, p, Mt) → p′

D₁ orientation transform on a single 0-indexed vertex coordinate
`p ∈ 0..Mt`, used for `Mesh{2}` face skeletons. `o = 0` is the
identity (`p′ = p`); `o = 1` is the reversal (`p′ = Mt − p`).

The cell-indexed analog is [`_neigh_p_cell`](@ref) (range `1..Mt`);
the runtime kernel variant operating on per-element 1-indexed face
nodes is `HexMeshes._neigh_p`.
"""
@inline _neigh_p_vertex(o::Integer, p::Integer, Mt::Integer) =
    o == 0 ? p : (Mt - p)

"""
    _neigh_p_cell(o, b, Mt) → b′

D₁ orientation transform on a single 1-indexed cell coordinate
`b ∈ 1..Mt`. The vertex-indexed analog is [`_neigh_p_vertex`](@ref).
"""
@inline _neigh_p_cell(o::Integer, b::Integer, Mt::Integer) =
    o == 0 ? b : (Mt + 1 - b)

"""
    _neigh_pq_vertex(o, p, q, Mt1, Mt2) → (p′, q′)

D₄ orientation transform on a pair of 0-indexed vertex coordinates
`(p, q) ∈ 0..Mt1 × 0..Mt2`, used for `Mesh{3}` face skeletons. The
eight elements `o ∈ 0..7` enumerate the four rotations and four
reflections of the square. `o = 0` is the identity; `o = 4..7` are
the reflections.

The cell-indexed analog is [`_neigh_pq_cell`](@ref); the runtime
kernel variant operating on per-element 1-indexed face nodes is
`HexMeshes._neigh_pq`.
"""
@inline function _neigh_pq_vertex(o::Integer, p::Integer, q::Integer,
                                    Mt1::Integer, Mt2::Integer)
    if     o == 0;  return (p,        q       )
    elseif o == 1;  return (q,        Mt1 - p )
    elseif o == 2;  return (Mt1 - p,  Mt2 - q )
    elseif o == 3;  return (Mt2 - q,  p       )
    elseif o == 4;  return (Mt1 - p,  q       )
    elseif o == 5;  return (q,        p       )
    elseif o == 6;  return (p,        Mt2 - q )
    else            return (Mt2 - q,  Mt1 - p )
    end
end

"""
    _neigh_pq_cell(o, b, c, Mt1, Mt2) → (b′, c′)

D₄ orientation transform on a pair of 1-indexed cell coordinates
`(b, c) ∈ 1..Mt1 × 1..Mt2`. The vertex-indexed analog is
[`_neigh_pq_vertex`](@ref).
"""
@inline function _neigh_pq_cell(o::Integer, b::Integer, c::Integer,
                                  Mt1::Integer, Mt2::Integer)
    if     o == 0;  return (b,             c            )
    elseif o == 1;  return (c,             Mt1 + 1 - b  )
    elseif o == 2;  return (Mt1 + 1 - b,   Mt2 + 1 - c  )
    elseif o == 3;  return (Mt2 + 1 - c,   b            )
    elseif o == 4;  return (Mt1 + 1 - b,   c            )
    elseif o == 5;  return (c,             b            )
    elseif o == 6;  return (b,             Mt2 + 1 - c  )
    else            return (Mt2 + 1 - c,   Mt1 + 1 - b  )
    end
end

# D-generic dispatchers
@inline _neigh_tangent_vertex(o, tangent::NTuple{1}, Mt::NTuple{1}) =
    (_neigh_p_vertex(o, tangent[1], Mt[1]),)
@inline _neigh_tangent_vertex(o, tangent::NTuple{2}, Mt::NTuple{2}) =
    _neigh_pq_vertex(o, tangent[1], tangent[2], Mt[1], Mt[2])

@inline _neigh_tangent_cell(o, tangent::NTuple{1}, Mt::NTuple{1}) =
    (_neigh_p_cell(o, tangent[1], Mt[1]),)
@inline _neigh_tangent_cell(o, tangent::NTuple{2}, Mt::NTuple{2}) =
    _neigh_pq_cell(o, tangent[1], tangent[2], Mt[1], Mt[2])

# Lexicographic encoding of (D-tuple, dims) → linear index.
# 0-indexed → 1-indexed: vid = v + 1; 1-indexed cells → e = e_lex + 1.

# Pre-dedup vertex id for vertex `idx` in patch `p`, given the patches'
# vertex-offset table.
@inline function _vid(p::Int, idx::NTuple{D, <:Integer}, d::NTuple{D, Int},
                       vert_offs::Vector{Int}) where {D}
    # Lex: idx[1] + (d[1]+1) * (idx[2] + (d[2]+1) * (idx[3] + ...))
    v = Int(idx[D])
    for ax in (D - 1):-1:1
        v = Int(idx[ax]) + (d[ax] + 1) * v
    end
    return vert_offs[p] + 1 + v
end

# Pre-dedup element id for 1-indexed cell `idx` in patch `p`.
@inline function _eid(p::Int, idx::NTuple{D, <:Integer}, d::NTuple{D, Int},
                       elem_offs::Vector{Int}) where {D}
    e = Int(idx[D]) - 1
    for ax in (D - 1):-1:1
        e = (Int(idx[ax]) - 1) + d[ax] * e
    end
    return elem_offs[p] + 1 + e
end

# Iterator over all 0-indexed vertex tuples for a patch with dims `d`.
@inline _vertex_iter(d::NTuple{D, Int}) where {D} =
    Iterators.product(ntuple(ax -> 0:d[ax], Val(D))...)

# Iterator over all 1-indexed cell tuples for a patch with dims `d`.
@inline _cell_iter(d::NTuple{D, Int}) where {D} =
    Iterators.product(ntuple(ax -> 1:d[ax], Val(D))...)

# Iterator over the 2^D corner offsets of a single cell (each entry in
# {0, 1} for each axis, in Gmsh-canonical tensor-product ordering).
# We just generate from a 0/1 tuple and convert to the Gmsh order at
# the call site.
const _GMSH_CORNERS_1D = ((0,),               (1,))
const _GMSH_CORNERS_2D = ((0, 0), (1, 0), (1, 1), (0, 1))
const _GMSH_CORNERS_3D = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
                          (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))
@inline _gmsh_corners(::Val{1}) = _GMSH_CORNERS_1D
@inline _gmsh_corners(::Val{2}) = _GMSH_CORNERS_2D
@inline _gmsh_corners(::Val{3}) = _GMSH_CORNERS_3D

# ----- Main builder --------------------------------------------------

"""
    _skeleton_to_mesh(skel::SkeletonMesh{D, T}) → Mesh{D, T}

Instantiate the full element-level `Mesh{D, T}` from a skeleton. `D`
must be `2` or `3` (the 1D path is a direct builder in `builders_1d.jl`).

1. Per-patch pre-dedup vertex ids `(p, idx...)`.
2. Union-find over face-shared ids using the skeleton's interior
   `FaceLink`s and the integer D₁ / D₄ orientation transform.
3. Dense canonical vertex ids `1..Nv`.
4. Coordinates from `_patch_vertex_position` at one representative per
   canonical id.
5. Per-element `vertex_idx`, `neighbour`, `neighbour_face`,
   `orientation`, `bdry`, `patch_id`, `patch_idx` tables.
6. Returns a `Mesh{D, T}` with all four patch fields populated.

No floating-point comparison is load-bearing.
"""
# =====================================================================
# `_skeleton_to_mesh` and its stages.
#
# The build runs as a sequence of single-purpose helpers sharing a
# `_UnionFind` over the pre-dedup vertex ids:
#
#   1. `_patch_offsets`               — per-patch vertex/element offsets.
#   2. `_unify_face_link_vertices!`   — dedup vertices shared across faces.
#   3. `_unify_shared_edge_vertices!` — dedup hanging-edge nodes (D=3 NC).
#   4. `_canonical_vertex_ids`        — dense 1..Nv ids for the uf roots.
#   5. `_evaluate_vertex_coords`      — one coordinate per canonical id.
#   6. `_nonconforming_overlaps`      — mortar segments per NC face.
#   7. `_build_element_tables`        — per-element connectivity tables.
# =====================================================================

# Union-find with path-halving + union-by-rank over the ids `1:n`.
struct _UnionFind
    parent :: Vector{Int}
    rank   :: Vector{Int}
end
_UnionFind(n::Integer) = _UnionFind(collect(1:n), zeros(Int, n))

function _uf_find!(uf::_UnionFind, x::Int)
    parent = uf.parent
    while parent[x] != x
        parent[x] = parent[parent[x]]
        x = parent[x]
    end
    return x
end

function _uf_union!(uf::_UnionFind, x::Int, y::Int)
    rx, ry = _uf_find!(uf, x), _uf_find!(uf, y)
    rx == ry && return
    rank = uf.rank
    if     rank[rx] < rank[ry]; uf.parent[rx] = ry
    elseif rank[rx] > rank[ry]; uf.parent[ry] = rx
    else;                       uf.parent[ry] = rx; rank[rx] += 1
    end
    return
end

# --- Stage 1: per-patch vertex / element offsets (exclusive prefix sums).
function _patch_offsets(skel::SkeletonMesh)
    np = length(skel.patches)
    vert_offs = Vector{Int}(undef, np + 1)
    elem_offs = Vector{Int}(undef, np + 1)
    vert_offs[1] = 0
    elem_offs[1] = 0
    for p in 1:np
        d = dims(skel.patches[p])
        vert_offs[p + 1] = vert_offs[p] + prod(d .+ 1)
        elem_offs[p + 1] = elem_offs[p] + prod(d)
    end
    return vert_offs, elem_offs
end

# --- Stage 2: walk every shared face link once and union its coincident
# vertices into `uf`. The `(p, f) < (p2, f2)` guard processes each pair
# exactly once even when the skeleton lists both halves (which it
# normally does, for symmetry).
#
# `InteriorLink` shares equal resolution: every seam vertex is
# deduplicated. `NonConformingLink` shares arbitrary p:q: only the
# vertices that coincide at common rational tangent fractions are
# deduplicated (`_match_neighbour_vertex`); the rest are hanging nodes
# that keep their own canonical id. For an equal-resolution
# `NonConformingLink` the latter reduces to the former.
function _unify_face_link_vertices!(uf::_UnionFind, skel::SkeletonMesh{D, T},
                                    vert_offs::Vector{Int}) where {D, T}
    np = length(skel.patches)
    nfaces = 2 * D
    for p in 1:np, f in 1:nfaces, link in skel.faces[f, p]
        (link.kind === InteriorLink || link.kind === NonConformingLink) || continue
        p2 = link.neigh_patch
        f2 = link.neigh_face
        ((p, f) < (p2, f2)) || continue
        o    = Int(link.orientation)
        d    = dims(skel.patches[p])
        d2   = dims(skel.patches[p2])
        Mt_A = _face_tangent_dims(f, d)     # NTuple{D-1, Int}
        if link.kind === InteriorLink
            for tangent in Iterators.product(ntuple(t -> 0:Mt_A[t], Val(D - 1))...)
                idx1 = _face_vert_to_idx(f, tangent, d)
                tangent2 = _neigh_tangent_vertex(o, tangent, Mt_A)
                idx2 = _face_vert_to_idx(f2, tangent2, d2)
                _uf_union!(uf, _vid(p, idx1, d, vert_offs),
                               _vid(p2, idx2, d2, vert_offs))
            end
        else
            Mt_B = _face_tangent_dims(f2, d2)
            for tangent in Iterators.product(ntuple(t -> 0:Mt_A[t], Val(D - 1))...)
                tangent2 = _match_neighbour_vertex_sub(tangent, Mt_A, Mt_B, o,
                                                       link.self_rect, link.nbr_rect)
                tangent2 === nothing && continue   # hanging node — no union
                idx1 = _face_vert_to_idx(f, tangent, d)
                idx2 = _face_vert_to_idx(f2, tangent2, d2)
                _uf_union!(uf, _vid(p, idx1, d, vert_offs),
                               _vid(p2, idx2, d2, vert_offs))
            end
        end
    end
    return uf
end

# --- Stage 3: shared-edge unification (D = 3, non-conforming only).
# A non-conforming face also subdivides the coarse edges on its
# boundary. Two patches can meet *only* along such an edge (sharing no
# face) — e.g. the four/three patches around an extraordinary edge —
# in which case the face-link union-find above never sees their
# coincident hanging-edge nodes and would give them distinct ids.
#
# Identify each shared patch edge by its two endpoints' *already
# deduplicated* canonical roots (corners always coincide via face
# links). Within one such edge, two interior vertices coincide iff
# they sit at the same exact rational position measured from the
# lower-rooted endpoint — an integer cross-multiply, no coordinates.
#
# Only needed when hanging nodes exist: in a conforming mesh diagonal
# patches are already unified transitively through shared faces, so a
# fully conforming build skips this pass entirely.
function _unify_shared_edge_vertices!(uf::_UnionFind, skel::SkeletonMesh{D, T},
                                      vert_offs::Vector{Int}) where {D, T}
    has_nonconforming = any(links -> any(l -> l.kind === NonConformingLink, links),
                            skel.faces)
    (D == 3 && has_nonconforming) || return uf
    np = length(skel.patches)
    # endpoint-root pair → (reduced fraction-from-low) → representative vid
    edge_groups = Dict{Tuple{Int, Int}, Dict{Tuple{Int, Int}, Int}}()
    for p in 1:np
        d = dims(skel.patches[p])
        for ea in 1:3                      # axis the edge runs along
            a1, a2 = ea == 1 ? (2, 3) : ea == 2 ? (1, 3) : (1, 2)
            for hi1 in (false, true), hi2 in (false, true)
                f1 = hi1 ? d[a1] : 0
                f2 = hi2 ? d[a2] : 0
                M  = d[ea]
                edge_idx(k) = ntuple(a -> a == ea ? k :
                                          (a == a1 ? f1 : f2), Val(3))
                v0 = _uf_find!(uf, _vid(p, edge_idx(0), d, vert_offs))
                v1 = _uf_find!(uf, _vid(p, edge_idx(M), d, vert_offs))
                v0 == v1 && continue       # degenerate (cannot happen)
                low_first = v0 < v1
                key = low_first ? (v0, v1) : (v1, v0)
                byfrac = get!(() -> Dict{Tuple{Int, Int}, Int}(),
                              edge_groups, key)
                for k in 0:M
                    vid = _vid(p, edge_idx(k), d, vert_offs)
                    num = low_first ? k : (M - k)
                    g   = gcd(num, M)       # gcd(0, M) == M ⇒ (0, 1)
                    frac = (num ÷ g, M ÷ g)
                    rep = get(byfrac, frac, 0)
                    rep == 0 ? (byfrac[frac] = vid) : _uf_union!(uf, rep, vid)
                end
            end
        end
    end
    return uf
end

# --- Stage 4: assign canonical dense ids `1..Nv` to the union-find roots.
function _canonical_vertex_ids(uf::_UnionFind, Nv_pre::Int)
    Nv = 0
    canon = zeros(Int, Nv_pre)
    for x in 1:Nv_pre
        if _uf_find!(uf, x) == x
            Nv += 1
            canon[x] = Nv
        end
    end
    final = Vector{Int}(undef, Nv_pre)
    for x in 1:Nv_pre
        final[x] = canon[_uf_find!(uf, x)]
    end
    return Nv, final
end

# --- Stage 5: evaluate one coordinate per canonical id.
function _evaluate_vertex_coords(skel::SkeletonMesh{D, T}, vert_offs::Vector{Int},
                                 final::Vector{Int}, Nv::Int) where {D, T}
    np = length(skel.patches)
    vertex_coords = Matrix{T}(undef, D, Nv)
    written = falses(Nv)
    for p in 1:np
        pd = skel.patches[p]
        d  = dims(pd)
        for vidx in _vertex_iter(d)
            id = final[_vid(p, vidx, d, vert_offs)]
            written[id] && continue
            x = _patch_vertex_position(pd, vidx)
            for ax in 1:D
                vertex_coords[ax, id] = x[ax]
            end
            written[id] = true
        end
    end
    @assert all(written)
    return vertex_coords
end

# --- Stage 6: precompute, per genuinely non-conforming link `(p, f)`, the
# element-face overlaps bucketed by self tangent-cell. Equal-resolution
# `NonConformingLink`s are *not* recorded here — they take the dense
# conforming path in `_build_element_tables` ("actually conforming"
# auto-detection).
function _nonconforming_overlaps(skel::SkeletonMesh{D, T}) where {D, T}
    np = length(skel.patches)
    nfaces = 2 * D
    nc_overlaps = Dict{Tuple{Int, Int}, Dict{NTuple{D - 1, Int}, Vector{NamedTuple}}}()
    for p in 1:np, f in 1:nfaces, link in skel.faces[f, p]
        link.kind === NonConformingLink || continue
        p2   = link.neigh_patch
        f2   = link.neigh_face
        o    = Int(link.orientation)
        d    = dims(skel.patches[p])
        d2   = dims(skel.patches[p2])
        Mt_A = _face_tangent_dims(f, d)
        Mt_B = _face_tangent_dims(f2, d2)
        # A full-face equal-resolution NonConformingLink is really
        # conforming — leave it to the dense path. A sub-rect link always
        # covers only part of the face, so it stays here even if the
        # resolutions happen to match.
        (_link_is_conforming(Mt_A, Mt_B, o) &&
            isempty(link.self_rect) && isempty(link.nbr_rect)) && continue
        # One coarse face may carry several sub-links (one per neighbour
        # block); merge their overlaps into a single per-`(p,f)` bucket and
        # tag each with its neighbour so the per-element fill can mix blocks.
        bucket = get!(() -> Dict{NTuple{D - 1, Int}, Vector{NamedTuple}}(),
                      nc_overlaps, (p, f))
        for ov in _face_overlaps_sub(Mt_A, Mt_B, o, link.self_rect, link.nbr_rect)
            push!(get!(() -> NamedTuple[], bucket, ov.a_cell),
                  (; ov..., nbr_patch = p2, nbr_face = f2, orient = o))
        end
    end
    return nc_overlaps
end

# --- Stage 7: populate the per-element connectivity / vertex / patch-
# metadata tables. Returns them as a NamedTuple for the assembling
# `_skeleton_to_mesh`.
#
# Mortar CSR accumulators: a non-conforming face gets `neighbour < 0`
# holding `-row`, with row `r`'s segments at
# `segments[rowptr[r] : rowptr[r+1]-1]`.
function _build_element_tables(skel::SkeletonMesh{D, T}, vert_offs::Vector{Int},
                               elem_offs::Vector{Int}, final::Vector{Int},
                               Ne::Int, nc_overlaps) where {D, T}
    np = length(skel.patches)
    nfaces = 2 * D
    ncorners      = 2^D
    vertex_idx    = Matrix{Int}(undef, ncorners, Ne)
    neighbour     = zeros(Int32, nfaces, Ne)
    neighbour_face = zeros(Int8, nfaces, Ne)
    orientation   = zeros(Int8, nfaces, Ne)
    bdry          = zeros(Int8, nfaces, Ne)

    patch_id  = Vector{Int32}(undef, Ne)
    patch_idx = Matrix{Int32}(undef, D, Ne)

    mortar_segments = MortarSegment{D - 1}[]
    mortar_rowptr   = Int32[1]

    OPP = _opposite_face(Val(D))
    corners = _gmsh_corners(Val(D))

    for p in 1:np
        pd = skel.patches[p]
        d  = dims(pd)
        for cidx in _cell_iter(d)
            # cidx is the 1-indexed (a, b[, c]) of the cell in the patch.
            e = _eid(p, cidx, d, elem_offs)

            # Per-element patch metadata.
            patch_id[e] = Int32(p)
            for ax in 1:D
                patch_idx[ax, e] = Int32(cidx[ax])
            end

            # Gmsh-canonical corner vertex ids.
            for (k, off) in enumerate(corners)
                vidx_corner = ntuple(ax -> Int(cidx[ax]) - 1 + Int(off[ax]), Val(D))
                vertex_idx[k, e] = final[_vid(p, vidx_corner, d, vert_offs)]
            end

            # Per-face neighbour / orientation / bdry.
            for f in 1:nfaces
                fa  = _fixed_axis(f)
                low = _is_low_face(f)
                at_patch_boundary = low ? (cidx[fa] == 1) : (cidx[fa] == d[fa])

                if !at_patch_boundary
                    # Within-patch sibling element.
                    nbr_cidx = ntuple(ax -> ax == fa ?
                                            (low ? cidx[ax] - 1 : cidx[ax] + 1) :
                                            cidx[ax], Val(D))
                    neighbour[f, e]      = _eid(p, nbr_cidx, d, elem_offs)
                    neighbour_face[f, e] = OPP[f]
                    orientation[f, e]    = Int8(0)
                elseif haskey(nc_overlaps, (p, f))
                    # Non-conforming face: emit one mortar segment per
                    # overlapping neighbour element-face — possibly across
                    # *several* neighbour blocks (each overlap carries its
                    # own neighbour). Flag with `neighbour < 0` → CSR row.
                    act = _face_cell_to_tangent(f, cidx)
                    for ov in nc_overlaps[(p, f)][act]
                        d2 = dims(skel.patches[ov.nbr_patch])
                        cidx2 = _face_cell_to_idx(ov.nbr_face, ov.b_cell, d2)
                        e2 = _eid(ov.nbr_patch, cidx2, d2, elem_offs)
                        push!(mortar_segments, MortarSegment{D - 1}(
                            Int32(e2), Int8(ov.nbr_face), Int8(ov.orient),
                            Int32.(ov.a_lo), Int32.(ov.a_hi), Int32.(ov.den_a),
                            Int32.(ov.b_lo), Int32.(ov.b_hi), Int32.(ov.den_b)))
                    end
                    push!(mortar_rowptr, Int32(length(mortar_segments) + 1))
                    neighbour[f, e] = Int32(-(length(mortar_rowptr) - 1))
                else
                    # Single-link face: boundary, or the dense conforming
                    # path (InteriorLink / PeriodicLink / equal-resolution
                    # full-face NonConformingLink).
                    link = skel.faces[f, p][1]
                    if link.kind === BoundaryLink
                        bdry[f, e] = link.boundary_tag
                    else
                        p2 = link.neigh_patch
                        f2 = link.neigh_face
                        o  = Int(link.orientation)
                        d2 = dims(skel.patches[p2])
                        Mt = _face_tangent_dims(f, d)
                        tangent_self = _face_cell_to_tangent(f, cidx)
                        tangent_nbr  = _neigh_tangent_cell(o, tangent_self, Mt)
                        cidx2 = _face_cell_to_idx(f2, tangent_nbr, d2)
                        neighbour[f, e]      = _eid(p2, cidx2, d2, elem_offs)
                        neighbour_face[f, e] = Int8(f2)
                        orientation[f, e]    = Int8(o)
                    end
                end
            end
        end
    end

    return (; vertex_idx, neighbour, neighbour_face, orientation, bdry,
            patch_id, patch_idx, mortar_segments, mortar_rowptr)
end

function _skeleton_to_mesh(skel::SkeletonMesh{D, T}) where {D, T}
    np = length(skel.patches)
    @assert size(skel.faces) == (2 * D, np)
    @assert D == 2 || D == 3

    vert_offs, elem_offs = _patch_offsets(skel)
    Nv_pre = vert_offs[end]
    Ne     = elem_offs[end]

    # Deduplicate vertices via union-find over the pre-dedup ids: first
    # the vertices shared across interior / non-conforming faces, then
    # (D = 3, non-conforming only) the hanging nodes shared along coarse
    # edges that no single face link covers.
    uf = _UnionFind(Nv_pre)
    _unify_face_link_vertices!(uf, skel, vert_offs)
    _unify_shared_edge_vertices!(uf, skel, vert_offs)

    Nv, final = _canonical_vertex_ids(uf, Nv_pre)
    vertex_coords = _evaluate_vertex_coords(skel, vert_offs, final, Nv)

    nc_overlaps = _nonconforming_overlaps(skel)
    t = _build_element_tables(skel, vert_offs, elem_offs, final, Ne, nc_overlaps)

    return Mesh{D, T}(Ne, t.neighbour, t.neighbour_face, t.orientation, t.bdry,
                     vertex_coords, t.vertex_idx;
                     patch_id              = t.patch_id,
                     patch_idx             = t.patch_idx,
                     patch_desc            = copy(skel.patches),
                     patch_element_offset  = elem_offs,
                     mortar = MortarTable{D - 1}(t.mortar_rowptr, t.mortar_segments))
end
