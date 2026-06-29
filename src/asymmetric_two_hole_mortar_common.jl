# ----------------------------------------------------------------------
# Shared parameter derivation for the ASYMMETRIC two-hole mortar meshes
# (`make_asymmetric_two_hole_disk_mortar_mesh` (2D) and
# `make_asymmetric_two_hole_ball_mortar_mesh` (3D)). The arithmetic is
# dimension-agnostic except for the corner diagonal `√D` (√2 in 2D, √3 in
# 3D), which sets the `R_mid` / `M_i` defaults so the outer inflation ring
# clears the outer-box corner.

# Derive the grid-aligned geometry + cell counts from the user inputs.
# Holes are normalised so `d1 ≤ d2` (radii follow). `L` is derived from the
# separation `s = d2 − d1` so the fill aligns: `h_f = s/(M_f + gap_cells)`,
# `L = M_f·h_f/2`, with `gap_cells` chosen from the `L` target (default
# `min(1.5·max(R1,R2), s/2)`) and bumped to keep `M_f + gap_cells` even so the
# cubic inner box around the 2:1 cube region lands on grid lines. Returns a
# NamedTuple of the normalised inputs and all derived quantities; the per-mesh
# builders add the boundary tags and the dimension-specific patches / wiring.
function _mortar_band_params(R1::Real, R2::Real, R_out::Real, d1::Real, d2::Real,
                             M::Int, corner_factor::Float64;
                             L::Union{Nothing, Real}, A_in::Union{Nothing, Real},
                             A_out::Union{Nothing, Real}, R_mid::Union{Nothing, Real},
                             M_f::Union{Nothing, Int}, M_h::Union{Nothing, Int},
                             M_i::Union{Nothing, Int}, M_s::Union{Nothing, Int})
    @assert M ≥ 1
    @assert R1 > 0 && R2 > 0 && R_out > 0

    R1f = Float64(R1);  R2f = Float64(R2);  Routf = Float64(R_out)
    d1f = Float64(d1);  d2f = Float64(d2)
    if d1f > d2f                                  # normalise d1 ≤ d2
        d1f, d2f = d2f, d1f
        R1f, R2f = R2f, R1f
    end
    @assert d2f > d1f  "the two holes must be at distinct positions"
    s  = d2f - d1f
    Mx = (d1f + d2f) / 2

    Mf = M_f === nothing ? max(2, 2 * round(Int, M / 4)) : M_f
    @assert Mf ≥ 2 && iseven(Mf)  "M_f must be a positive even integer"

    Lmax    = max(R1f, R2f)
    Ltarget = L === nothing ? min(1.5 * Lmax, s / 2) : Float64(L)
    @assert Ltarget > Lmax  "cube half-side L must exceed both radii"
    gap_cells = max(0, round(Int, Mf * (s - 2 * Ltarget) / (2 * Ltarget)))
    isodd(gap_cells) && (gap_cells += 1)          # keep M_f + gap_cells even
    hf = s / (Mf + gap_cells)
    Lf = Mf * hf / 2
    @assert Lf > Lmax  "derived cube half-side L = $(Lf) does not exceed the " *
                       "larger radius $(Lmax); increase the separation or lower L"
    touching = gap_cells == 0

    half_x   = s / 2 + Lf                          # local x half-extent of cube region
    A_in_req = A_in === nothing ? 2 * half_x : Float64(A_in)
    @assert A_in_req > half_x  "inner box must contain the hole cubes (A_in > s/2 + L)"
    n_xe = max(1, round(Int, (A_in_req - half_x) / hf))
    n_ye = n_xe + (Mf + gap_cells) ÷ 2
    A_inf = Lf + n_ye * hf                         # inner-box half-side (cube)
    N     = 2 * n_ye + Mf                          # tangential cells per edge
    @assert N == 2 * n_xe + 2 * Mf + gap_cells

    A_out_req = A_out === nothing ? A_inf + max(hf, 2 * abs(Mx)) : Float64(A_out)
    n_t = max(1, round(Int, (A_out_req - A_inf) / hf))
    while n_t * hf ≤ abs(Mx); n_t += 1; end        # ensure the inner box fits inside
    A_outf = A_inf + n_t * hf
    @assert A_outf > A_inf + abs(Mx)  "outer box must contain the offset inner box"
    hout = 2 * A_outf / N

    Rmf = R_mid === nothing ? 1.5 * corner_factor * A_outf : Float64(R_mid)
    @assert corner_factor * A_outf < Rmf  "R_mid must enclose the outer-box corner (√D·A_out)"
    @assert isinf(Routf) || Rmf < Routf  "R_mid must be inside the outer sphere R_out"

    hh  = 2 * Lf / M                               # fine (hole-cube) spacing
    Mh1 = M_h === nothing ? max(1, round(Int, (Lf - R1f) / hh)) : M_h
    Mh2 = M_h === nothing ? max(1, round(Int, (Lf - R2f) / hh)) : M_h
    Mi  = M_i === nothing ?
          max(1, round(Int, (Rmf - (1 + corner_factor) / 2 * A_outf) / hout)) : M_i
    Ms  = M_s !== nothing ? M_s :
          isinf(Routf) ? Mf :
          max(1, round(Int, (Routf - Rmf) / hout))
    @assert Mh1 ≥ 1 && Mh2 ≥ 1 && Mi ≥ 1 && Ms ≥ 1

    return (; R1f, R2f, Routf, d1f, d2f, Mx, Mf, gap_cells, Lf, touching,
            n_xe, n_ye, A_inf, N, A_outf, n_t, Rmf, Mh1, Mh2, Mi, Ms)
end
