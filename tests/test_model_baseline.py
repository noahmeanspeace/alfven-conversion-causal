import mpmath as mp
import numpy as np
import pytest

from src import model as m


def test_symbolic_dispersion():
    assert m.symbolic_identities() == (0, 0)


@pytest.mark.parametrize("z", [.2, 2**-.5, 1.5, 6., 11.9, 12., 25.])
def test_maxwellian_response_from_velocity_integral(z):
    # Integration along a lower parallel line implements the retarded pole;
    # no Faddeeva/Dawson function in the reference route.
    with mp.workdps(55):
        zz = mp.mpf(z)
        def integrand(s):
            v = s - mp.j/2
            return mp.exp(-v*v)/(v-zz)
        plasma_z = mp.quad(integrand, [-mp.inf, -3, 0, 3, zz, mp.inf])/mp.sqrt(mp.pi)
        reference = complex(2*zz**2*(1+zz*plasma_z))
    assert abs(m.parallel_response(z)-reference) < 3e-13*max(1, abs(reference))


@pytest.mark.parametrize("x", [m.X_LEFT, 0, m.X_RIGHT])
def test_local_signed_flux_identity(x):
    a, b, q = m.slab(x, .1)
    d, g = m.blocks(a,b,q)
    u = np.array([.1+1.12j, -.7+.2j, 1-1j, -.45j])
    # Individual reactive terms are ~1e6 in these units. Sum them in
    # high precision to resolve the zero flux derivative in either lead.
    with mp.workdps(55):
        e, v = mp.matrix(u[:2].tolist()), mp.matrix(u[2:].tolist())
        de, dv = 1j*mp.matrix(d.tolist())*v, 1j*mp.matrix(g.tolist())*e
        derivative = mp.re((de.H*v + e.H*dv)[0])/2
        loss = q.imag*abs((mp.matrix(b.tolist()).T*e)[0])**2/2
        assert abs(derivative+loss) < 1e-12*max(1,loss)
    assert loss >= 0
    if x:
        assert loss == 0


def test_ports_and_direction_reversal():
    for x, expected in [(m.X_LEFT, [1,-1]), (m.X_RIGHT, [-1,1])]:
        a,k,_ = m.equilibrium(x,0.)
        _,_,q = m.slab(x,0.)
        assert np.all(np.sign(np.real(m.normal_roots_squared(a,k,q))) == expected)
    for rho2, sign in [(.35,-1),(1.,0),(1.7,1)]:
        step = 1e-5
        vg = (m.fluid_omega(.8+step,.2,1.1,1,1,rho2)-
              m.fluid_omega(.8-step,.2,1.1,1,1,rho2))/(2*step)
        assert np.sign(vg) == sign
        omega = m.fluid_omega(.8,.2,1.1,1,1,rho2)
        # 1/Q has the sign of the radial flux for positive k_x.
        inverse_q = (1.1**2*rho2-omega**2)/omega**2
        assert abs(inverse_q) < 1e-14 if not sign else np.sign(inverse_q) == sign


def test_degeneracy_and_physical_correction():
    a,k,t = m.equilibrium(0,0)
    _,_,q = m.slab(0,0)
    assert k*k*t == a == 1
    assert .75 < (q*m.D_REF**2).imag < .77
    assert np.isclose(m.layer_width(.125)/m.layer_width(1), .5)
    with pytest.raises(ValueError):
        m.layer_width(0)
    dx = 1e-7
    slope = m.scaled_resonance_slope()
    for x in [-dx, dx]:
        a,k,t = m.equilibrium(x,0)
        qf = a/(m.D_REF**2*(k*k*t-1))
        _,shear = m.normal_roots_squared(a,k,qf)
        double_zero_limit = -slope/(.1*15/(8*m.X_RIGHT))
        assert abs(shear*m.D_REF**2-double_zero_limit) < .002


@pytest.mark.parametrize("magnitude,toward", [(.98,True),(1.02,False)])
@pytest.mark.parametrize("flank", [-1,1])
def test_outgoing_flux_relative_to_rational_surface(magnitude,toward,flank):
    # Auxiliary pure-pitch shear m=x with rational surface x=0 and
    # resonances |x|=1. Sign is measured relative to the rational surface.
    temp = 2. if toward else .5
    x = flank*magnitude
    q = 1/(m.D_REF**2*(x**2*temp-1))
    perp2 = q*(1-x**2)
    kx = -flank*np.sqrt(perp2-(m.K_T**2-x**2))
    flux = kx*perp2/(2*q)
    assert np.sign(x*flux) == (-1 if toward else 1)
    assert np.sign((x-flank)*flux) == 1

