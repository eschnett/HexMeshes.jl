# ----------------------------------------------------------------------
# Non-conforming block interfaces: exact rational face-overlap topology.
#
# When two patches share a face at *different* tangent resolutions
# (arbitrary p:q), their element-faces only line up at shared corners and
# at common rational tangent fractions. This file computes, with
# integer-only arithmetic, how each self-side (A) element-face overlaps
# the differently-sized neighbour-side (B) element-faces — the data that
# populates the mesh's `MortarTable` (see `topology.jl`).
#
# Everything here is build-time host code; no floating point is
# load-bearing, matching the dedup philosophy of `_skeleton_to_mesh`.
# ----------------------------------------------------------------------

# ----- Exact rational comparison on (num, den) with den > 0 -----------

@inline _frac_lt(n1::Integer, d1::Integer, n2::Integer, d2::Integer) =
    n1 * d2 < n2 * d1
@inline _frac_eq(n1::Integer, d1::Integer, n2::Integer, d2::Integer) =
    n1 * d2 == n2 * d1

# ----- Orientation as a per-tangent-axis permutation + flip -----------
#
# The face-orientation group element `o` acts on the unit face square by
# permuting and/or reflecting its tangent axes — independent of
# resolution. `_orient_axes(o, Val(Dm1))` decomposes `o` into, *indexed
# by the self (A) tangent axis* `t`:
#
#   * `perm[t]` — the neighbour (B) tangent axis that A-axis `t` maps to.
#   * `flip[t]` — whether the coordinate direction reverses along it.
#
# These mirror the integer cell maps `_neigh_p_cell` (D₁) and
# `_neigh_pq_cell` (D₄) in `skeleton.jl`; the equivalence is checked in
# the tests by reproducing the conforming neighbour for equal resolution.

@inline _orient_axes(o::Integer, ::Val{1}) = ((1,), (o != 0,))

@inline function _orient_axes(o::Integer, ::Val{2})
    if     o == 0;  return ((1, 2), (false, false))
    elseif o == 1;  return ((2, 1), (true,  false))
    elseif o == 2;  return ((1, 2), (true,  true ))
    elseif o == 3;  return ((2, 1), (false, true ))
    elseif o == 4;  return ((1, 2), (true,  false))
    elseif o == 5;  return ((2, 1), (false, false))
    elseif o == 6;  return ((1, 2), (false, true ))
    else            return ((2, 1), (true,  true ))
    end
end

"""
    mortar_orientation_axes(o, ::Val{Dm1}) → (perm, flip)

Decompose a face-orientation code `o` (D₁ for `Mesh{2}`, D₄ for `Mesh{3}`)
into a per-tangent-axis permutation and reflection, *indexed by the self (A)
tangent axis* `t`:

* `perm[t]` — the neighbour (B) tangent axis that A-axis `t` maps to.
* `flip[t]` — whether the coordinate direction reverses along it.

Public accessor for the orientation decomposition used to build mortar
coupling operators in downstream packages (e.g. the CG-SEM constraint
operator). `Dm1 = D - 1` is the face tangent dimension.
"""
@inline mortar_orientation_axes(o::Integer, v::Val) = _orient_axes(o, v)

# Inverse permutation of a length-`Dm1` permutation tuple.
@inline function _inv_perm(perm::NTuple{Dm1, Int}) where {Dm1}
    ntuple(Val(Dm1)) do j
        t = 0
        for s in 1:Dm1
            perm[s] == j && (t = s)
        end
        t
    end
end

# ----- Per-axis overlap of two equal-extent partitions ----------------
#
# Along one tangent axis the self face is cut into `MtA` equal cells and
# the neighbour face (in the *A coordinate direction*, i.e. flip handled
# by the caller) into `MtB` equal cells. Returns one entry per overlapping
# (A-cell, B-cell) pair as
#
#   (ac, bc, a_lo, a_hi, b_lo, b_hi)
#
# where `a_lo/a_hi` are the overlap in A-cell `ac`'s element-local `[0,1]`
# with denominator `MtB`, and `b_lo/b_hi` the same in B-cell `bc`'s local
# `[0,1]` with denominator `MtA`. All exact integers.
function _axis_overlaps(MtA::Int, MtB::Int)
    out = NTuple{6, Int}[]
    for ac in 1:MtA, bc in 1:MtB
        # Overlap of [(ac-1)/MtA, ac/MtA] and [(bc-1)/MtB, bc/MtB],
        # tested over the common denominator MtA*MtB.
        lo = max((ac - 1) * MtB, (bc - 1) * MtA)
        hi = min(ac * MtB, bc * MtA)
        hi > lo || continue
        a_lo = max(0,   (bc - 1) * MtA - (ac - 1) * MtB)   # / MtB
        a_hi = min(MtB,  bc      * MtA - (ac - 1) * MtB)   # / MtB
        b_lo = max(0,   (ac - 1) * MtB - (bc - 1) * MtA)   # / MtA
        b_hi = min(MtA,  ac      * MtB - (bc - 1) * MtA)   # / MtA
        push!(out, (ac, bc, a_lo, a_hi, b_lo, b_hi))
    end
    return out
end

# ----- Whole-face overlap enumeration ---------------------------------
#
# Pure topology: given the self / neighbour tangent dims `Mt_A`, `Mt_B`
# (each `NTuple{Dm1, Int}`, in their own axis order) and the orientation
# `o`, return every element-face overlap as a NamedTuple
#
#   (a_cell, b_cell,
#    a_lo, a_hi, den_a,     # self-side rect, in A tangent-axis order
#    b_lo, b_hi, den_b)     # neigh-side rect, in B tangent-axis order
#
# with `a_cell` a 1-indexed self tangent-cell tuple and `b_cell` the
# 1-indexed neighbour tangent-cell tuple (B axis order). For a conforming
# link (`Mt_A == Mt_B` up to the orientation's axis permutation) this
# yields exactly one full-face overlap per self cell whose `b_cell` equals
# the conforming neighbour `_neigh_tangent_cell(o, ., Mt_A)`.
function _face_overlaps(Mt_A::NTuple{Dm1, Int}, Mt_B::NTuple{Dm1, Int},
                        o::Integer) where {Dm1}
    perm, flip = _orient_axes(o, Val(Dm1))
    invp = _inv_perm(perm)
    # Per A-axis overlaps; B count along A-axis t is Mt_B[perm[t]].
    per_axis = ntuple(t -> _axis_overlaps(Mt_A[t], Mt_B[perm[t]]), Val(Dm1))

    out = NamedTuple[]
    for combo in Iterators.product(per_axis...)
        # combo[t] = (ac, bc, a_lo, a_hi, b_lo, b_hi) for A-axis t,
        # with bc / b_lo / b_hi expressed in the A coordinate direction.
        a_cell = ntuple(t -> combo[t][1], Val(Dm1))
        a_lo   = ntuple(t -> combo[t][3], Val(Dm1))
        a_hi   = ntuple(t -> combo[t][4], Val(Dm1))
        den_a  = ntuple(t -> Mt_B[perm[t]], Val(Dm1))

        # Re-express the neighbour side in B's own axis order, applying
        # the per-axis flip (reverse cell index and local interval).
        b_cell = ntuple(Val(Dm1)) do j
            t   = invp[j]
            bcA = combo[t][2]
            flip[t] ? (Mt_B[j] + 1 - bcA) : bcA
        end
        b_lo = ntuple(Val(Dm1)) do j
            t = invp[j]
            flip[t] ? (Mt_A[t] - combo[t][6]) : combo[t][5]
        end
        b_hi = ntuple(Val(Dm1)) do j
            t = invp[j]
            flip[t] ? (Mt_A[t] - combo[t][5]) : combo[t][6]
        end
        den_b = ntuple(j -> Mt_A[invp[j]], Val(Dm1))

        push!(out, (a_cell = a_cell, b_cell = b_cell,
                    a_lo = a_lo, a_hi = a_hi, den_a = den_a,
                    b_lo = b_lo, b_hi = b_hi, den_b = den_b))
    end
    return out
end

# ----- Hanging-node matching ------------------------------------------
#
# Map a self (A) face vertex — 0-indexed tangent tuple `k` with
# `k[t] ∈ 0..Mt_A[t]` — to the *coincident* neighbour (B) face vertex, or
# return `nothing` if it is a hanging node (no B grid point lands there).
# Exact integer test: the B-frame fraction `num/Mt_A[t]` must equal some
# `j/Mt_B[perm[t]]`, i.e. `Mt_A[t] ∣ num·Mt_B[perm[t]]`. Returns the
# coincident B vertex as a 0-indexed tangent tuple in B axis order.
#
# For a conforming link (equal resolution) every vertex matches and the
# result equals `_neigh_tangent_vertex(o, k, Mt_A)`.
function _match_neighbour_vertex(k::NTuple{Dm1, Int}, Mt_A::NTuple{Dm1, Int},
                                 Mt_B::NTuple{Dm1, Int}, o::Integer) where {Dm1}
    perm, flip = _orient_axes(o, Val(Dm1))
    invp = _inv_perm(perm)
    jvals = ntuple(Val(Dm1)) do t
        num  = flip[t] ? (Mt_A[t] - k[t]) : k[t]   # B-frame numerator / Mt_A[t]
        prod = num * Mt_B[perm[t]]
        (prod % Mt_A[t] == 0) ? (prod ÷ Mt_A[t]) : -1
    end
    any(==(-1), jvals) && return nothing
    return ntuple(j -> jvals[invp[j]], Val(Dm1))   # reorder to B axis order
end

# Is this link conforming? Equal resolution along every shared axis (under
# the orientation's permutation) — the case the dense fast path handles.
@inline function _link_is_conforming(Mt_A::NTuple{Dm1, Int},
                                     Mt_B::NTuple{Dm1, Int},
                                     o::Integer) where {Dm1}
    perm, _ = _orient_axes(o, Val(Dm1))
    all(ntuple(t -> Mt_A[t] == Mt_B[perm[t]], Val(Dm1)))
end

# ======================================================================
# Sub-rectangle generalization: one block face touching SEVERAL neighbour
# faces. Each (sub-)link covers a sub-interval `pa = [pa_lo, pa_hi]` of the
# self axis and maps onto a sub-interval `pb = [pb_lo, pb_hi]` of the
# neighbour axis (one side always full = `[0,1]` under the aligned
# full-to-sub rule). The build-time math uses `Rational{Int}` — still exact
# integers, no floating point — which keeps the affine sub-rect maps simple.
# The `*_sub` functions reduce to their plain counterparts above when both
# sub-rects are full (empty `rect` vectors); this is checked in the tests.
# ======================================================================

# Sub-interval [lo, hi] of axis `t` from a `rect` (empty ⇒ whole face).
@inline _rect_axis(rect::Vector{NTuple{3, Int}}, t::Int) =
    isempty(rect) ? (0 // 1, 1 // 1) :
    (rect[t][1] // rect[t][3], rect[t][2] // rect[t][3])

# A reduced rational `[lo, hi]` (each in `[0,1]`) → integer `(lo, hi, den)`
# with a common denominator.
@inline function _rat_pair_to_int(lo::Rational{Int}, hi::Rational{Int})
    d = lcm(denominator(lo), denominator(hi))
    return (numerator(lo) * (d ÷ denominator(lo)),
            numerator(hi) * (d ÷ denominator(hi)), d)
end

# Per-axis overlaps when the neighbour's `MtB`-cell grid maps onto the
# self sub-interval `pa` via the neighbour sub-interval `pb` (with `flip`).
# Returns `(ac, bc, a_lo, a_hi, b_lo, b_hi)` with the element-local overlap
# as `Rational`s in each cell's own `[0,1]`. Reduces to `_axis_overlaps`
# when `pa = pb = [0,1]`, `flip = false`.
function _axis_overlaps_sub(MtA::Int, MtB::Int,
                            pa_lo::Rational{Int}, pa_hi::Rational{Int},
                            pb_lo::Rational{Int}, pb_hi::Rational{Int},
                            flip::Bool)
    pa_len = pa_hi - pa_lo
    pb_len = pb_hi - pb_lo
    # affine maps between self (A) and neighbour (B) coordinates
    mapBtoA(xB) = (s = (xB - pb_lo) / pb_len; pa_lo + (flip ? 1 - s : s) * pa_len)
    mapAtoB(xA) = (s = (xA - pa_lo) / pa_len; pb_lo + (flip ? 1 - s : s) * pb_len)
    R = Tuple{Int, Int, Rational{Int}, Rational{Int}, Rational{Int}, Rational{Int}}
    out = R[]
    for ac in 1:MtA, bc in 1:MtB
        A_lo = (ac - 1) // MtA; A_hi = ac // MtA
        Ac_lo = max(A_lo, pa_lo); Ac_hi = min(A_hi, pa_hi)
        Ac_hi > Ac_lo || continue
        B_lo = (bc - 1) // MtB; B_hi = bc // MtB
        Bc_lo = max(B_lo, pb_lo); Bc_hi = min(B_hi, pb_hi)
        Bc_hi > Bc_lo || continue
        m1 = mapBtoA(Bc_lo); m2 = mapBtoA(Bc_hi)
        mB_lo = min(m1, m2); mB_hi = max(m1, m2)
        P_lo = max(Ac_lo, mB_lo); P_hi = min(Ac_hi, mB_hi)
        P_hi > P_lo || continue
        a_lo = (P_lo - A_lo) * MtA; a_hi = (P_hi - A_lo) * MtA
        x1 = mapAtoB(P_lo); x2 = mapAtoB(P_hi)
        b1 = (x1 - B_lo) * MtB; b2 = (x2 - B_lo) * MtB
        b_lo = min(b1, b2); b_hi = max(b1, b2)
        push!(out, (ac, bc, a_lo, a_hi, b_lo, b_hi))
    end
    return out
end

# Whole-face overlaps for a (sub-)link. Same NamedTuple shape as
# `_face_overlaps`; reduces to it when `self_rect`/`nbr_rect` are empty.
function _face_overlaps_sub(Mt_A::NTuple{Dm1, Int}, Mt_B::NTuple{Dm1, Int},
                            o::Integer, self_rect::Vector{NTuple{3, Int}},
                            nbr_rect::Vector{NTuple{3, Int}}) where {Dm1}
    perm, flip = _orient_axes(o, Val(Dm1))
    invp = _inv_perm(perm)
    per_axis = ntuple(Val(Dm1)) do t
        pal, pah = _rect_axis(self_rect, t)
        pbl, pbh = _rect_axis(nbr_rect, perm[t])
        _axis_overlaps_sub(Mt_A[t], Mt_B[perm[t]], pal, pah, pbl, pbh, flip[t])
    end
    out = NamedTuple[]
    for combo in Iterators.product(per_axis...)
        a_cell = ntuple(t -> combo[t][1], Val(Dm1))
        aconv  = ntuple(t -> _rat_pair_to_int(combo[t][3], combo[t][4]), Val(Dm1))
        a_lo   = ntuple(t -> aconv[t][1], Val(Dm1))
        a_hi   = ntuple(t -> aconv[t][2], Val(Dm1))
        den_a  = ntuple(t -> aconv[t][3], Val(Dm1))
        # neighbour side, reindexed to B's tangent-axis order (flip is
        # already baked into the b-local values by `_axis_overlaps_sub`).
        b_cell = ntuple(j -> combo[invp[j]][2], Val(Dm1))
        bconv  = ntuple(j -> _rat_pair_to_int(combo[invp[j]][5], combo[invp[j]][6]),
                        Val(Dm1))
        b_lo   = ntuple(j -> bconv[j][1], Val(Dm1))
        b_hi   = ntuple(j -> bconv[j][2], Val(Dm1))
        den_b  = ntuple(j -> bconv[j][3], Val(Dm1))
        push!(out, (a_cell = a_cell, b_cell = b_cell,
                    a_lo = a_lo, a_hi = a_hi, den_a = den_a,
                    b_lo = b_lo, b_hi = b_hi, den_b = den_b))
    end
    return out
end

# Hanging-node match for a (sub-)link: the self vertex `k` coincides with a
# neighbour grid vertex iff it lies in the self sub-rect and maps to an
# integer neighbour grid position. Reduces to `_match_neighbour_vertex`
# when both rects are full.
function _match_neighbour_vertex_sub(k::NTuple{Dm1, Int}, Mt_A::NTuple{Dm1, Int},
                                     Mt_B::NTuple{Dm1, Int}, o::Integer,
                                     self_rect::Vector{NTuple{3, Int}},
                                     nbr_rect::Vector{NTuple{3, Int}}) where {Dm1}
    perm, flip = _orient_axes(o, Val(Dm1))
    invp = _inv_perm(perm)
    jvals = ntuple(Val(Dm1)) do t
        pal, pah = _rect_axis(self_rect, t)
        pbl, pbh = _rect_axis(nbr_rect, perm[t])
        xA = k[t] // Mt_A[t]
        (pal <= xA <= pah) || return -1
        s  = (xA - pal) / (pah - pal)
        xB = pbl + (flip[t] ? 1 - s : s) * (pbh - pbl)
        j  = xB * Mt_B[perm[t]]
        (denominator(j) == 1 && 0 <= numerator(j) <= Mt_B[perm[t]]) ?
            numerator(j) : -1
    end
    any(==(-1), jvals) && return nothing
    return ntuple(j -> jvals[invp[j]], Val(Dm1))
end

# ======================================================================
# Mesh-level mortar topology queries (consumed by downstream discretization
# packages to build non-conforming coupling operators). Pure topology — no
# floating point, no basis / DOF information.
# ======================================================================

"""
    mortar_interface_groups(mesh::Mesh) → Vector{(master_faces, slave_faces)}

Partition every non-conforming face of `mesh` into interface groups, each
split into a `master` and a `slave` list of `(face, element)` pairs.

Every mortar segment links a face to a neighbour face on the OPPOSITE side of
an interface, so the overlap graph is bipartite: a BFS 2-colouring of each
connected component separates the two sides (this also handles one coarse face
split among several finer faces — one colour class is that single coarse face,
the other is all the finer faces). The coarser side (fewer faces; ties broken
by component order) is taken as the `master`; its interface DOFs stay
independent while the `slave` side's are eliminated by L²-projection.

Pure mesh topology: uses only `mesh.conn.neighbour` and
[`mortar_segments`](@ref). Returns `[]` for a conforming mesh.
"""
function mortar_interface_groups(mesh::Mesh{D}) where {D}
    nfaces = 2D
    faces = Tuple{Int, Int}[]
    idx = Dict{Tuple{Int, Int}, Int}()
    for e in 1:mesh.Ne, f in 1:nfaces
        if mesh.conn.neighbour[f, e] < 0
            idx[(f, e)] = length(faces) + 1
            push!(faces, (f, e))
        end
    end
    nf = length(faces)
    adj = [Int[] for _ in 1:nf]
    for (fe, i) in idx
        for seg in mortar_segments(mesh, fe[1], fe[2])
            nb = (Int(seg.nbr_face), Int(seg.nbr_elem))
            haskey(idx, nb) && push!(adj[i], idx[nb])
        end
    end

    color = fill(-1, nf)
    groups = Tuple{Vector{Tuple{Int, Int}}, Vector{Tuple{Int, Int}}}[]
    for start in 1:nf
        color[start] == -1 || continue
        # BFS 2-colour the component rooted at `start`.
        color[start] = 0
        queue = [start]
        comp = [start]
        head = 1
        while head <= length(queue)
            u = queue[head]
            head += 1
            for v in adj[u]
                if color[v] == -1
                    color[v] = 1 - color[u]
                    push!(queue, v)
                    push!(comp, v)
                else
                    @assert color[v] != color[u] "mortar overlap graph is not bipartite at faces $(faces[u]) / $(faces[v])"
                end
            end
        end
        side0 = [faces[i] for i in comp if color[i] == 0]
        side1 = [faces[i] for i in comp if color[i] == 1]
        master, slave = length(side0) <= length(side1) ? (side0, side1) : (side1, side0)
        push!(groups, (master, slave))
    end
    return groups
end

"""
    assert_nested_mortar(mesh::Mesh)

Throw an `ArgumentError` unless every non-conforming interface of `mesh` is a
**nested integer refinement** — i.e. across each interface the finer side's
element-face boundaries land on the coarser side's, so each mortar segment
covers a FULL element face on at least one side along every tangent axis.

Coprime resolution jumps (e.g. 2:3) produce segments that are partial on BOTH
sides; the L²-projected mortar coupling is still well defined for them but only
converges sub-optimally (it is *not* a polynomial-exact interpolation). Callers
that rely on spectral accuracy (the CG-SEM constraint operator) assert this up
front rather than degrade silently. Returns `nothing` for a conforming mesh.
"""
function assert_nested_mortar(mesh::Mesh{D}) where {D}
    is_conforming(mesh) && return nothing
    nfaces = 2D
    for e in 1:mesh.Ne, f in 1:nfaces
        mesh.conn.neighbour[f, e] < 0 || continue
        for seg in mortar_segments(mesh, f, e)
            for t in 1:(D - 1)
                aful = seg.a_lo[t] == 0 && seg.a_hi[t] == seg.den_a[t]
                bful = seg.b_lo[t] == 0 && seg.b_hi[t] == seg.den_b[t]
                (aful || bful) || throw(ArgumentError(
                    "non-nested (coprime) mortar interface at face $f of element $e, " *
                    "tangent axis $t: overlap is partial on both sides " *
                    "(a = $(seg.a_lo[t])/$(seg.den_a[t])..$(seg.a_hi[t])/$(seg.den_a[t]), " *
                    "b = $(seg.b_lo[t])/$(seg.den_b[t])..$(seg.b_hi[t])/$(seg.den_b[t])). " *
                    "Use nested integer refinement (one side's cell count divides the other)."))
            end
        end
    end
    return nothing
end
