"""Direct port, spatial evolution and energy checks for the kinetic slab."""

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp

from src import connection, model
from src.energy_ledger import energy_ledger, particle_loss, two_port_balance
from src.ode_solver import airy_ivp, lead_modes, solve_slab


@pytest.mark.parametrize("side, x, outward", [
    ("left", model.X_LEFT, -1),
    ("right", model.X_RIGHT, 1),
])
def test_cold_port_roots_and_flux_orthogonality(side, x, outward):
    lead = lead_modes(side, 0)
    a, b, q = model.slab(x, 0)
    d, g = model.blocks(a, b, q)
    fast2, extra2 = model.normal_roots_squared(a, model.K_T*b[1], q)
    expected = {"fast": fast2, "extraordinary": extra2}
    modes = [lead.incident, lead.fast, lead.extraordinary]
    for mode in modes + [lead.growing]:
        e, v = mode.state[:2], mode.state[2:]
        np.testing.assert_allclose(mode.kx**2, expected[mode.branch], rtol=1e-12)
        np.testing.assert_allclose(d@v, mode.kx*e, rtol=3e-12, atol=3e-13)
        np.testing.assert_allclose(g@e, mode.kx*v, rtol=3e-12, atol=2e-9)

    def pairing(u, v):
        return (np.vdot(u[:2], v[2:]) + np.vdot(u[2:], v[:2]))/4

    for i, mode in enumerate(modes):
        for other in modes[i+1:]:
            assert abs(pairing(mode.state, other.state)) < 1e-12
    assert abs(lead.incident.flux+outward) < 2e-14
    for mode in (lead.fast, lead.extraordinary):
        if mode.propagating:
            assert abs(mode.flux-outward) < 2e-14
        else:
            assert mode.kx.imag*outward > 0 and mode.flux == 0
    assert lead.growing.kx.imag*outward < 0
    if side == "right":
        assert lead.extraordinary.kx.real < 0 < lead.extraordinary.flux


def advance_fields_and_loss(solution):
    """Restart an unscaled IVP on short intervals, directly contracting the original equations."""
    def rhs(x, u):
        a, b, q = model.slab(x, solution.gap)
        e, v = u[:2], u[2:4]
        ep = b@e
        dv = a*e + (q-a)*b*ep
        dv[0] -= model.K_T**2*e[0]
        de = [v[0], (1-model.K_T**2/a)*v[1]]
        return np.r_[1j*np.asarray(de), 1j*dv, q.imag*abs(ep)**2/2]

    x = np.linspace(model.X_LEFT, model.X_RIGHT, 17)
    u = solution.state(x)
    integrated = 0.
    for i, (lo, hi) in enumerate(zip(x[:-1], x[1:])):
        step = solve_ivp(rhs, (lo, hi), np.r_[u[:, i], 0j], method="DOP853",
                         rtol=2e-12, atol=1e-14)
        assert step.success, step.message
        end = step.y[:, -1]
        np.testing.assert_allclose(end[:2], u[:2, i+1], rtol=0., atol=8e-11)
        np.testing.assert_allclose(end[2:4], u[2:, i+1], rtol=0., atol=3e-8)
        integrated += end[4].real
    return integrated


@pytest.mark.parametrize("gap", [-0.2, -0.001, 0., 0.001, 0.2])
def test_kinetic_scattering_and_independent_particle_work(gap):
    sol = solve_slab(gap)
    ledger = energy_ledger(sol)
    assert abs(ledger["incident"]-1) < 2e-14
    assert ledger["transmitted_fast"] == ledger["converted_left"] == 0
    for key in ("reflected_fast", "converted_right", "particle_loss"):
        assert 0 < ledger[key] < 1
    assert abs(ledger["residual"]) < 1e-10
    assert abs(advance_fields_and_loss(sol)-ledger["particle_loss"]) < 1e-10

    p = sol.profile()
    assert p["U"].shape == (4, len(p["x"]))
    np.testing.assert_array_equal(p["E_parallel"], (p["b"]*p["e"]).sum(axis=0))
    assert np.min(p["loss_density"]) >= 0
    assert np.max(np.diff(p["flux"])) < 1e-10
    assert abs(p["flux"][0] - (1-ledger["reflected_fast"])) < 1e-12
    assert abs(p["flux"][-1] - ledger["converted_right"]) < 1e-12
    for j, lead, coeffs in [(0, sol.left, sol.left_amplitudes),
                             (-1, sol.right, sol.right_amplitudes)]:
        boundary = coeffs[0]*lead.fast.state + coeffs[1]*lead.extraordinary.state
        if j == 0:
            boundary += lead.incident.state
        np.testing.assert_allclose(p["U"][:, j], boundary, rtol=5e-13, atol=2e-12)


@pytest.mark.parametrize("gap", [-.2, 0., .2])
def test_profile_and_ledger_refinement(gap):
    coarse = solve_slab(gap)
    fine = solve_slab(gap, mesh_points=241, tol=3e-9)
    assert fine.max_rms_residual <= 3e-9
    x = np.linspace(model.X_LEFT, model.X_RIGHT, 173)
    a, b = coarse.profile(x), fine.profile(x)
    np.testing.assert_allclose(a["e"], b["e"], rtol=0., atol=2e-11)
    np.testing.assert_allclose(a["v"], b["v"], rtol=0., atol=2e-9)
    np.testing.assert_allclose(a["flux"], b["flux"], rtol=0., atol=5e-11)
    l1, l2 = energy_ledger(coarse), energy_ledger(fine)
    for key in ("reflected_fast", "converted_right", "particle_loss"):
        assert abs(l1[key]-l2[key]) < 1e-10
    assert abs(particle_loss(fine, panels=16, order=12)-l2["particle_loss"]) < 1e-11


def test_cold_slab_is_lossless_with_mode_conversion():
    sol = solve_slab(1.)
    ledger = energy_ledger(sol)
    assert ledger["particle_loss"] == 0.
    assert ledger["converted_right"] > 0.
    assert abs(ledger["reflected_fast"]+ledger["converted_right"]-1) < 1e-10
    assert np.ptp(sol.profile()["flux"]) < 1e-10


def test_crossover_full_two_port_passivity():
    left=solve_slab(0.,tol=3e-9)
    right=solve_slab(0.,incident_port="right",tol=3e-9)
    scattering,work=two_port_balance(left,right)
    assert abs(energy_ledger(right)["residual"]) < 1e-10
    assert np.linalg.norm(scattering-scattering.T) < 1e-10
    assert np.linalg.eigvalsh(work).min() > 0
    assert np.linalg.norm(scattering.conj().T@scattering+work-np.eye(2)) < 1e-10


def test_direct_airy_ivp_against_m2_contour_for_both_gap_signs():
    # Gamma moments at z=0 calculated by real elementary quadrature.
    gamma1 = 3*quad(lambda s: np.exp(-s**3), 0, np.inf, epsabs=2e-14, epsrel=2e-14)[0]
    gamma2 = 3*quad(lambda s: s*np.exp(-s**3), 0, np.inf, epsabs=2e-14, epsrel=2e-14)[0]
    ai0 = 1/(3**(2/3)*gamma2)
    aip0 = -1/(3**(1/3)*gamma1)
    z = np.array([-2., -.5, .5, 2.])
    reference = np.array([[float(connection.contour_ai(zz, k, dps=50)) for zz in z]
                          for k in (0, 1)])
    for gap in (-.2, -.001, .001, .2):
        sign = -np.sign(gap)
        ell = model.layer_width(gap)
        x = sign*ell*z
        field = airy_ivp(x/ell, sign, initial=(ai0, sign*aip0))
        field[1] *= sign  # convert d/d(x/ell) to d/dz
        np.testing.assert_allclose(field, reference, rtol=1e-12, atol=0.)
