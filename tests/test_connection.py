"""Airy connection checks using exact algebra, contour integration and real-axis IVPs."""

import pytest
import sympy as sp
from mpmath import mp

from src import connection as airy


@pytest.fixture
def ctx():
    with mp.workdps(65):
        yield mp


def test_symbolic_reduction_and_connection():
    x, t, z = sp.symbols("x t z", real=True)
    ell, slope = sp.symbols("ell a", positive=True)
    f = sp.Function("f")
    for sign in (-1, 1):
        coordinate = -sign*x/ell
        delta = sign*slope*ell**3
        original = sp.diff(f(coordinate), x, 2) + slope*x/delta*f(coordinate)
        reduced = (sp.diff(f(z), z, 2) - z*f(z)).subs(z, coordinate) / ell**2
        assert sp.simplify(original - reduced) == 0

    kernel = sp.exp(t**3 / 3 - z*t)
    assert sp.simplify(sp.diff(kernel, z, 2) - z*kernel - sp.diff(kernel, t)) == 0
    p = (1 + sp.I) / sp.sqrt(2)
    q = sp.conjugate(p)
    connection = sp.Matrix([[p, q/2], [q, p/2]])
    # Columns of the traveling frame in the common sqrt(pi)*(Ai,Bi) basis.
    waves = sp.Matrix([[-sp.I*p, sp.I*q], [p, q]])
    assert sp.simplify(waves * connection - sp.diag(2, 1)) == sp.zeros(2)
    assert sp.simplify(connection.det()) == sp.I
    assert sp.simplify(q/p) == -sp.I


def test_real_scale_and_singular_limit(ctx):
    for d in ("8", "-8", "1e-51", "-1e-51"):
        delta = ctx.mpf(d)
        ell = airy.layer_scale(d, 2, dps=65)
        assert abs(ell**3 / (abs(delta)/2) - 1) < ctx.mpf("1e-62")
        assert abs(airy.airy_coordinate(-3*ell, d, ell, dps=65) - 3*ctx.sign(delta)) < ctx.mpf("1e-62")
    assert airy.layer_scale("1e-30", 1) < airy.layer_scale("1e-15", 1)
    for delta, slope in [(0, 1), (1, 0), (1, -2), ("nan", 1)]:
        with pytest.raises(ValueError):
            airy.layer_scale(delta, slope)
    for delta, ell in [(0, 1), (1, 0), (-1, -2)]:
        with pytest.raises(ValueError):
            airy.airy_coordinate(1, delta, ell)
    with pytest.raises(ValueError):
        airy.connection_matrix(dps=39)


@pytest.mark.parametrize("z", [-7, 0, 3])
def test_frames_connection_and_flux(ctx, z):
    ev = airy.airy_basis(z, dps=65)
    waves = airy.airy_basis(z, "oscillatory", dps=65)
    connection = airy.connection_matrix(dps=65)
    scattering = airy.reflection_matrix(dps=65)
    tol = ctx.mpf("1e-57")
    assert (connection.rows, connection.cols) == (2, 2)
    assert (scattering.rows, scattering.cols) == (1, 1)
    assert ctx.norm(waves*connection - ev) < tol
    assert abs(ctx.det(ev) - 2) < tol
    assert abs(ctx.det(waves) + 2j) < tol
    assert abs(ctx.det(connection) - 1j) < tol
    for j, sign in enumerate((1, -1)):
        current = (waves[0, j].conjugate() * waves[1, j]).imag
        assert abs(current - sign) < tol
    assert abs(scattering[0, 0] + 1j) < tol
    assert abs(abs(scattering[0, 0])**2 - 1) < tol


def test_wkb_normalization(ctx):
    r = ctx.mpf(150)
    theta = 2*r**ctx.mpf("1.5")/3
    waves = airy.airy_basis(-r, "oscillatory", dps=65)
    ev = airy.airy_basis(r, dps=65)
    for j, sign in enumerate((-1, 1)):
        scale = r**(-ctx.one/4)
        assert abs(waves[0, j] / (scale*ctx.expj(sign*theta)) - 1) < ctx.mpf("8e-5")
        assert abs(ev[0, j] / (scale*ctx.exp(sign*theta)) - 1) < ctx.mpf("8e-5")


@pytest.mark.parametrize("z,saddle,parameters", [
    (4, 0, (0, 1, 3, 9)),
    (-4, 1, ("0.15", "0.5", 1, 2, 8)),
    (0, 0, (0, 1, 3, 9)),
])
def test_contour_is_steepest_descent(ctx, z, saddle, parameters):
    for branch in (-1, 1):
        point, _ = airy.contour_point(z, saddle, branch, dps=65)
        phase0 = point**3 / 3 - z*point
        assert abs(point**2 - z) < ctx.mpf("1e-60")
        for s in parameters:
            t, tangent = airy.contour_point(z, s, branch, dps=65)
            phase = t**3 / 3 - z*t
            rate = (t*t - z) * tangent
            assert abs(phase.imag - phase0.imag) < ctx.mpf("1e-58")
            assert abs(rate.imag) < ctx.mpf("1e-58")
            if ctx.mpf(s) != saddle:
                assert phase.real < phase0.real
                assert (ctx.mpf(s) - saddle) * rate.real < 0


@pytest.mark.parametrize("z", [-6, "-0.125", 0, "0.125", 12])
def test_contour_value_and_derivative(ctx, z):
    for k in (0, 1):
        direct = ctx.airyai(ctx.mpf(z), k)
        integral = airy.contour_ai(z, k, dps=55)
        assert abs(integral / direct - 1) < ctx.mpf("1e-45")


def test_independent_ivp_and_contour_recover_connection(ctx):
    ai0 = 1/(3**(2*ctx.one/3) * ctx.gamma(2*ctx.one/3))
    aip0 = -1/(3**(ctx.one/3) * ctx.gamma(ctx.one/3))
    root_pi = ctx.sqrt(ctx.pi)
    connection = airy.connection_matrix(dps=65)
    for direction in (-1, 1):
        def rhs(v, state):
            derivative, second = airy.airy_rhs(direction*v, state)
            return direction*derivative, direction*second

        if direction < 0:
            waves = airy.contour_traveling_basis(-2, dps=60)
        else:
            waves = airy.airy_basis(2, "oscillatory", dps=65)
        target = waves * connection
        for j, start in enumerate((
            (2*root_pi*ai0, 2*root_pi*aip0),
            (ctx.sqrt(3)*root_pi*ai0, -ctx.sqrt(3)*root_pi*aip0),
        )):
            integrated = ctx.odefun(rhs, 0, start, degree=44)(2)
            assert max(abs(target[k, j] - integrated[k]) for k in (0, 1)) < ctx.mpf("1e-48")


def test_detuning_and_attenuation_limits(ctx):
    response = airy.attenuated_return_modulus
    for d in (1, "0.001"):
        assert abs(response(1, d, 1, 0) - 1) < ctx.mpf("1e-55")
    assert abs(response(1, "0.001", 1, "1e-18") - 1) < ctx.mpf("3e-14")
    assert response(1, "1e-18", 1, "0.001") < ctx.mpf("1e-12")
    assert response(1, "1e-22", 1, "0.0001") < ctx.mpf("1e-38")
