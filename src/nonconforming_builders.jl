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

    faces = Matrix{FaceLink}(undef, 4, 2)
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

    faces = Matrix{FaceLink}(undef, 6, 2)
    # Boundary faces (everything but the shared ±x seam).
    faces[1, 1] = boundary_link(1)
    for f in 3:6; faces[f, 1] = boundary_link(f); end
    faces[2, 2] = boundary_link(2)
    for f in 3:6; faces[f, 2] = boundary_link(f); end
    faces[2, 1] = nonconforming_link(2, 1, 0) # left +x ↔ right −x
    faces[1, 2] = nonconforming_link(1, 2, 0) # right −x ↔ left +x

    return _skeleton_to_mesh(SkeletonMesh{3, T}([pl, pr], faces))
end
