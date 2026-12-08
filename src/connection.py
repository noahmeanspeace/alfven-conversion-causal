"""Exact Airy frames for u_zz = z*u. Rows of each frame are (u, du/dz)."""

from operator import index

from mpmath import mp


def _context(dps):
    dps = index(dps)
    if dps < 40:
        raise ValueError("dps must be at least 40")
    ctx = mp.clone()
    ctx.dps = dps
    return ctx


def _real(ctx, value, name):
    value = ctx.mpf(value)
    if not ctx.isfinite(value):
        raise ValueError(f"{name} must be finite and real")
    return value


def layer_scale(delta, slope, *, dps=60):
    """Width ell for k_perp^2 = slope*x/delta with positive slope."""
    ctx = _context(dps)
    delta = _real(ctx, delta, "delta")
    slope = _real(ctx, slope, "slope")
    if delta == 0 or slope <= 0:
        raise ValueError("the Airy layer requires nonzero delta and positive slope")
    return ctx.cbrt(abs(delta) / slope)


def airy_coordinate(x, delta, ell, *, dps=60):
    """Return -sign(delta)*x/ell for a finite positive real width."""
    ctx = _context(dps)
    x = _real(ctx, x, "x")
    delta = _real(ctx, delta, "delta")
    ell = _real(ctx, ell, "ell")
    if delta == 0 or ell <= 0:
        raise ValueError("the coordinate requires nonzero delta and positive ell")
    return -ctx.sign(delta) * x / ell


def airy_rhs(z, state):
    """First-order RHS for state (u, du/dz), compatible with solve_ivp."""
    value, derivative = state
    return derivative, z * value


def connection_matrix(*, dps=60):
    """Map (decay, grow) coefficients to (incident, outgoing) coefficients."""
    ctx = _context(dps)
    p = ctx.expj(ctx.pi / 4)
    q = p.conjugate()
    return mp.matrix([[p, q / 2], [q, p / 2]])


def reflection_matrix(*, dps=60):
    """One-port amplitude map with zero growing coefficient."""
    ctx = _context(dps)
    return mp.matrix([[-ctx.j]])


def airy_basis(z, basis="evanescent", *, dps=60):
    """Fundamental matrix with columns (D,G) or (I,O), in canonical units."""
    ctx = _context(dps)
    z = _real(ctx, z, "z")
    root_pi = ctx.sqrt(ctx.pi)
    if basis == "evanescent":
        return mp.matrix([
            [2 * root_pi * ctx.airyai(z, k), root_pi * ctx.airybi(z, k)]
            for k in (0, 1)
        ])
    if basis != "oscillatory":
        raise ValueError("basis must be 'evanescent' or 'oscillatory'")
    # O = 2 sqrt(pi) exp(-i*pi/12) Ai(omega*z). Its conjugate is I.
    omega = ctx.expj(2 * ctx.pi / 3)
    prefactor = 2 * root_pi * ctx.expj(-ctx.pi / 12)
    outgoing = [prefactor * omega**k * ctx.airyai(omega * z, k) for k in (0, 1)]
    return mp.matrix([[v.conjugate(), v] for v in outgoing])


def _upper_path(ctx, z):
    """Return a map s -> (t, dt/ds) on the upper path in the t plane."""
    if z > 0:
        def upper(s):
            x = ctx.sqrt(z + s*s / 3)
            return ctx.mpc(x, s), ctx.mpc(s / (3*x), 1)
    elif z < 0:
        b = ctx.sqrt(-z)

        def upper(s):
            if s <= 0:
                raise ValueError("negative-z contour requires parameter > 0")
            h = ctx.sqrt((s + 2) / (3*s))
            dx = h * (s*s + s + 1) / (s * (s + 2))
            return b * ctx.mpc((s - 1)*h, s), b * ctx.mpc(dx, 1)
    else:
        ray = ctx.expj(ctx.pi / 3)

        def upper(s):
            return ray * s, ray
    return upper


def contour_point(z, parameter, branch=1, *, dps=60):
    """Return (t, dt/dparameter). Integrate lower (-1) in reverse, upper (+1) forward.

    For z>=0 the parameter starts at 0. For z<0 it starts at 0+ on the
    negative real asymptote and passes through the saddle at parameter 1.
    """
    ctx = _context(dps)
    z = _real(ctx, z, "z")
    parameter = _real(ctx, parameter, "parameter")
    if parameter < 0 or branch not in (-1, 1):
        raise ValueError("expected parameter >= 0 and branch in {-1,+1}")
    t, tangent = _upper_path(ctx, z)(parameter)
    if branch == -1:
        return t.conjugate(), tangent.conjugate()
    return t, tangent


def contour_ai(z, derivative=0, *, dps=60):
    """Compute Ai or Ai' by both oriented steepest paths, without Airy calls."""
    ctx = _context(dps)
    z = _real(ctx, z, "z")
    if derivative not in (0, 1):
        raise ValueError("derivative must be 0 or 1")
    if z >= 0:
        path = _upper_path(ctx, z)
        b = ctx.sqrt(z)
        saddle_phase = -2 * z * b / 3
        width = 1 / ctx.sqrt(1 + b)

        def integrand(v):
            s = width * v
            t, tangent = path(s)
            # Re(Phi)-Phi(saddle), with the common exponential removed.
            if z == 0:
                exponent = -s**3 / 3
            else:
                exponent = -s*s * (8*t.real + 2*z/(t.real + b)) / 9
            return width * ((-t)**derivative * tangent).imag * ctx.exp(exponent)

        integral = ctx.quad(integrand, [0, 1, ctx.inf])
        return ctx.exp(saddle_phase) * integral / ctx.pi

    return _negative_component(ctx, z, derivative).imag


def _negative_component(ctx, z, derivative):
    """Upper thimble integral divided by pi, equal to Bi^(k) + i Ai^(k)."""
    path = _upper_path(ctx, z)
    b = ctx.sqrt(-z)
    saddle_phase = ctx.expj(2 * b**3 / 3)
    width = 1 / (1 + b**ctx.mpf("1.5"))

    def integrand(s):
        t, tangent = path(s)
        # The level curve has constant imaginary phase even far from the saddle.
        h = ctx.sqrt((s + 2) / (3*s))
        exponent = -2 * b**3 * (s - 1)**2 * h * (2*s + 1)**2 / (9*s)
        return saddle_phase * (-t)**derivative * tangent * ctx.exp(exponent)

    def through_saddle(v):
        right = 1 + width * v
        left = 1 / right
        return width * (integrand(right) + left**2 * integrand(left))

    return ctx.quad(through_saddle, [0, 1, ctx.inf]) / ctx.pi


def contour_traveling_basis(z, *, dps=60):
    """Integrate the incident/outgoing frame through the two saddles at z<0."""
    ctx = _context(dps)
    z = _real(ctx, z, "z")
    if z >= 0:
        raise ValueError("the two oscillatory saddles require z < 0")
    factor = ctx.sqrt(ctx.pi) * ctx.expj(-ctx.pi / 4)
    outgoing = [factor * _negative_component(ctx, z, k) for k in (0, 1)]
    return mp.matrix([[v.conjugate(), v] for v in outgoing])


def attenuated_return_modulus(distance, delta_abs, slope, epsilon, *, dps=60):
    """Exact local |reflected/incident| for the explicit detuning d -> d-i*epsilon.

    The port lies distance L into the propagating side, d=abs(delta).
    Evaluate the two analytically continued traveling waves separately.
    """
    ctx = _context(dps)
    distance = _real(ctx, distance, "distance")
    d = _real(ctx, delta_abs, "delta_abs")
    slope = _real(ctx, slope, "slope")
    epsilon = _real(ctx, epsilon, "epsilon")
    if distance <= 0 or d <= 0 or slope <= 0 or epsilon < 0:
        raise ValueError("distance, delta_abs and slope must be positive and epsilon >= 0")
    r = distance * (slope / ctx.mpc(d, -epsilon))**(ctx.one / 3)
    omega = ctx.expj(2 * ctx.pi / 3)
    return abs(ctx.airyai(-omega*r) / ctx.airyai(-omega.conjugate()*r))
