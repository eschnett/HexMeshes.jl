# ----------------------------------------------------------------------
# Reference builders for non-conforming block interfaces.
#
# These glue two axis-aligned `Cubic` patches across a shared face whose
# tangent resolutions differ (arbitrary p:q), producing hanging nodes and
# a `MortarTable`. They are the smallest end-to-end exercise of the
# non-conforming pipeline (`nonconforming.jl` + `_skeleton_to_mesh`) and
# double as test fixtures. The shared face uses orientation 0 (the two
# patches sit side by side along `+x`, tangent axes aligned).
#
# Boundary tags follow the package convention `-x=1, +x=2, -y=3, +y=4,
# -z=5, +z=6`; the shared `+x`/`-x` faces carry no tag.
# ----------------------------------------------------------------------

"""
    make_nonconforming_quad_mesh(::Type{T}, Mx, My_left, My_right;
                            x0 = 0, x1 = 1, y0 = 0, y1 = 1) → Mesh{2, T}

Two `Cubic` quad patches sharing the vertical line `x = (x0+x1)/2`: the
left patch `[x0, xm] × [y0, y1]` is `Mx × My_left`, the right patch
`[xm, x1] × [y0, y1]` is `Mx × My_right`. When `My_left ≠ My_right` the
shared edge is **non-conforming** (resolution ratio `My_left : My_right`),
with hanging nodes and a populated `mortar` table; equal resolutions yield
an ordinary conforming mesh.
"""
function make_nonconforming_quad_mesh(::Type{T}, Mx::Int, My_left::Int,
                                 My_right::Int;
                                 x0 = 0, x1 = 1, y0 = 0, y1 = 1) where {T}
    @assert Mx ≥ 1 && My_left ≥ 1 && My_right ≥ 1
    xlo, xhi = T(x0), T(x1)
    ylo, yhi = T(y0), T(y1)
    xm = (xlo + xhi) / 2

    pl = PatchDesc(PatchCubic{2, T}((Mx, My_left),  (xlo, ylo), (xm,  yhi)))
    pr = PatchDesc(PatchCubic{2, T}((Mx, My_right), (xm,  ylo), (xhi, yhi)))

    faces = Matrix{Vector{FaceLink}}(undef, 4, 2)
    faces[1, 1] = boundary_link(1)            # left patch −x
    faces[3, 1] = boundary_link(3)            # left patch −y
    faces[4, 1] = boundary_link(4)            # left patch +y
    faces[2, 2] = boundary_link(2)            # right patch +x
    faces[3, 2] = boundary_link(3)            # right patch −y
    faces[4, 2] = boundary_link(4)            # right patch +y
    faces[2, 1] = nonconforming_link(2, 1, 0) # left +x ↔ right −x
    faces[1, 2] = nonconforming_link(1, 2, 0) # right −x ↔ left +x

    return _skeleton_to_mesh(SkeletonMesh{2, T}([pl, pr], faces))
end

"""
    make_nonconforming_hex_mesh(::Type{T}, Mx, Myz_left, Myz_right;
                           x0 = 0, x1 = 1, y0 = 0, y1 = 1, z0 = 0, z1 = 1)
        → Mesh{3, T}

Two `Cubic` hex patches sharing the plane `x = (x0+x1)/2`: the left patch
is `Mx × Myz_left × Myz_left`, the right patch
`Mx × Myz_right × Myz_right`. When `Myz_left ≠ Myz_right` the shared face
is **non-conforming** (a square `Myz_left² : Myz_right²` interface),
producing hanging face-interior and hanging edge nodes plus a populated
`mortar` table.
"""
function make_nonconforming_hex_mesh(::Type{T}, Mx::Int, Myz_left::Int,
                                Myz_right::Int;
                                x0 = 0, x1 = 1, y0 = 0, y1 = 1,
                                z0 = 0, z1 = 1) where {T}
    @assert Mx ≥ 1 && Myz_left ≥ 1 && Myz_right ≥ 1
    xlo, xhi = T(x0), T(x1)
    ylo, yhi = T(y0), T(y1)
    zlo, zhi = T(z0), T(z1)
    xm = (xlo + xhi) / 2

    pl = PatchDesc(PatchCubic{3, T}((Mx, Myz_left,  Myz_left),
                                    (xlo, ylo, zlo), (xm,  yhi, zhi)))
    pr = PatchDesc(PatchCubic{3, T}((Mx, Myz_right, Myz_right),
                                    (xm,  ylo, zlo), (xhi, yhi, zhi)))

    faces = Matrix{Vector{FaceLink}}(undef, 6, 2)
    # Boundary faces (everything but the shared ±x seam).
    faces[1, 1] = boundary_link(1)
    for f in 3:6; faces[f, 1] = boundary_link(f); end
    faces[2, 2] = boundary_link(2)
    for f in 3:6; faces[f, 2] = boundary_link(f); end
    faces[2, 1] = nonconforming_link(2, 1, 0) # left +x ↔ right −x
    faces[1, 2] = nonconforming_link(1, 2, 0) # right −x ↔ left +x

    return _skeleton_to_mesh(SkeletonMesh{3, T}([pl, pr], faces))
end

"""
    make_split_quad_mesh(::Type{T}, MxA, MyA, Mr, MyB, MyC;
                         x0 = 0, x1 = 2, y0 = 0, y1 = 1) → Mesh{2, T}

A coarse `Cubic` quad whose `+x` face is **split among two finer
neighbour blocks** (one face touching several block faces). The coarse
block A is `[x0, xm] × [y0, y1]` (`MxA × MyA`); the right half `[xm, x1]`
is two stacked blocks B `[y0, ym]` (`Mr × MyB`) and C `[ym, y1]`
(`Mr × MyC`), where `xm`, `ym` are the midpoints. A's `+x` face is the
exact union of B's and C's `−x` faces, each covering half of it; B and C
also share the conforming edge at `y = ym`.
"""
function make_split_quad_mesh(::Type{T}, MxA::Int, MyA::Int, Mr::Int,
                              MyB::Int, MyC::Int;
                              x0 = 0, x1 = 2, y0 = 0, y1 = 1) where {T}
    @assert MxA ≥ 1 && MyA ≥ 1 && Mr ≥ 1 && MyB ≥ 1 && MyC ≥ 1
    xlo, xhi = T(x0), T(x1)
    ylo, yhi = T(y0), T(y1)
    xm = (xlo + xhi) / 2
    ym = (ylo + yhi) / 2

    A = PatchDesc(PatchCubic{2, T}((MxA, MyA), (xlo, ylo), (xm,  yhi)))
    B = PatchDesc(PatchCubic{2, T}((Mr,  MyB), (xm,  ylo), (xhi, ym )))
    C = PatchDesc(PatchCubic{2, T}((Mr,  MyC), (xm,  ym ), (xhi, yhi)))

    faces = Matrix{Vector{FaceLink}}(undef, 4, 3)
    # Coarse block A (patch 1).
    faces[1, 1] = boundary_link(1)             # −x
    faces[3, 1] = boundary_link(3)             # −y
    faces[4, 1] = boundary_link(4)             # +y
    # A's +x face is split: lower half → B, upper half → C (B/C fully
    # cover their halves, so their `nbr_rect` stays full / empty).
    faces[2, 1] = [nonconforming_sublink(2, 1, 0; self_rect = [(0, 1, 2)]),
                   nonconforming_sublink(3, 1, 0; self_rect = [(1, 2, 2)])]
    # Fine block B (patch 2): −x maps onto A's lower half.
    faces[1, 2] = [nonconforming_sublink(1, 2, 0; nbr_rect = [(0, 1, 2)])]
    faces[2, 2] = boundary_link(2)             # +x
    faces[3, 2] = boundary_link(3)             # −y
    faces[4, 2] = interior_link(3, 3, 0)       # +y ↔ C −y (conforming)
    # Fine block C (patch 3): −x maps onto A's upper half.
    faces[1, 3] = [nonconforming_sublink(1, 2, 0; nbr_rect = [(1, 2, 2)])]
    faces[2, 3] = boundary_link(2)             # +x
    faces[3, 3] = interior_link(2, 4, 0)       # −y ↔ B +y (conforming)
    faces[4, 3] = boundary_link(4)             # +y

    return _skeleton_to_mesh(SkeletonMesh{2, T}([A, B, C], faces))
end

"""
    make_split_hex_mesh(::Type{T}, MxA, MyzA, Mr, Mf;
                        x0 = 0, x1 = 2, y0 = 0, y1 = 1, z0 = 0, z1 = 1)
        → Mesh{3, T}

A coarse `Cubic` hex whose `+x` face is **split among a 2×2 grid of four
finer neighbour blocks**. The coarse block A is `[x0, xm] × [y0,y1] × [z0,z1]`
(`MxA × MyzA × MyzA`); the right half `[xm, x1]` is tiled by four blocks of
`Mr × Mf × Mf` over the `(y, z)` quadrants. A's `+x` face is the exact union
of the four blocks' `−x` faces; the blocks meet each other on conforming
faces, and all four meet along the central `x`-edge at `(y, z) = (ym, zm)`.
"""
function make_split_hex_mesh(::Type{T}, MxA::Int, MyzA::Int, Mr::Int, Mf::Int;
                             x0 = 0, x1 = 2, y0 = 0, y1 = 1,
                             z0 = 0, z1 = 1) where {T}
    @assert MxA ≥ 1 && MyzA ≥ 1 && Mr ≥ 1 && Mf ≥ 1
    xlo, xhi = T(x0), T(x1)
    ylo, yhi = T(y0), T(y1)
    zlo, zhi = T(z0), T(z1)
    xm = (xlo + xhi) / 2
    ym = (ylo + yhi) / 2
    zm = (zlo + zhi) / 2

    quad(j) = j == 0 ? (0, 1, 2) : (1, 2, 2)       # half-axis sub-rect
    ybnd = (ylo, ym, yhi)
    zbnd = (zlo, zm, zhi)
    fp(jy, jz) = 2 + jy + 2 * jz                    # fine-block patch id

    patches = Vector{PatchDesc{3, T}}(undef, 5)
    patches[1] = PatchDesc(PatchCubic{3, T}((MxA, MyzA, MyzA),
                                            (xlo, ylo, zlo), (xm, yhi, zhi)))
    for jz in 0:1, jy in 0:1
        patches[fp(jy, jz)] = PatchDesc(PatchCubic{3, T}((Mr, Mf, Mf),
            (xm,  ybnd[jy + 1], zbnd[jz + 1]),
            (xhi, ybnd[jy + 2], zbnd[jz + 2])))
    end

    faces = Matrix{Vector{FaceLink}}(undef, 6, 5)
    # Coarse block A (patch 1): all boundary except the split +x face.
    faces[1, 1] = boundary_link(1)
    for f in 3:6; faces[f, 1] = boundary_link(f); end
    faces[2, 1] = [nonconforming_sublink(fp(jy, jz), 1, 0;
                       self_rect = [quad(jy), quad(jz)])
                   for jz in 0:1 for jy in 0:1]

    # Four fine blocks.
    for jz in 0:1, jy in 0:1
        p = fp(jy, jz)
        faces[1, p] = [nonconforming_sublink(1, 2, 0;
                           nbr_rect = [quad(jy), quad(jz)])]   # −x → A quadrant
        faces[2, p] = boundary_link(2)                          # +x
        faces[3, p] = jy == 0 ? boundary_link(3) :
                      interior_link(fp(0, jz), 4, 0)            # −y ↔ lower +y
        faces[4, p] = jy == 1 ? boundary_link(4) :
                      interior_link(fp(1, jz), 3, 0)            # +y ↔ upper −y
        faces[5, p] = jz == 0 ? boundary_link(5) :
                      interior_link(fp(jy, 0), 6, 0)            # −z ↔ lower +z
        faces[6, p] = jz == 1 ? boundary_link(6) :
                      interior_link(fp(jy, 1), 5, 0)            # +z ↔ upper −z
    end

    return _skeleton_to_mesh(SkeletonMesh{3, T}(patches, faces))
end
