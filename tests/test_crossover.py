import mpmath as mp
import pytest
import sympy as sy

from src.crossover import central_perp_squared, driven_layer


def test_two_ordered_limits_and_joint_path():
    h,g=sy.symbols("h g", real=True, positive=True)
    p=central_perp_squared(g,1+sy.I*h)
    assert sy.limit(sy.limit(p,h,0),g,0) == 0
    assert sy.limit(sy.limit(p,g,0),h,0) == -1
    assert sy.simplify(sy.limit(p.subs(h,g),g,0)+2*sy.I/(1+2*sy.I)) == 0
    with mp.workdps(60):
        a=mp.mpf("1e-20")
        assert abs(central_perp_squared(a,1+1j*a*a)) < 3*a
        assert abs(central_perp_squared(a*a,1+1j*a)+1) < a


@pytest.mark.parametrize("sign", [-1,1])
def test_forced_connection(sign):
    with mp.workdps(55):
        for z in [-3,0,4]:
            u=lambda x: driven_layer(x,sign)
            assert abs(mp.diff(u,z,2)-z*u(z)-1) < mp.mpf("1e-49")
        # Strip the algebraic particular solution -pi*(-Hi).
        z=-12
        free=driven_layer(z,sign)-mp.pi*mp.scorerhi(z)
        expected=-mp.pi*(mp.airybi(z)-1j*sign*mp.airyai(z))
        assert abs(free-expected)<mp.mpf("1e-48")

