"""Cold transverse polarization and retarded parallel electron dielectric.

Lengths are in v_A0/omega, tangential H in E/(mu0*v_A0).
The frequency is positive and fields vary as exp(i*K*z-i*omega*t).
"""

import numpy as np
from scipy.special import wofz

K_T = 1.12
X_RIGHT = 0.018
X_LEFT = -X_RIGHT
D_REF = 6e-4


def parallel_response(zeta):
    """Return 2*zeta**2 * (1+zeta*Z) on the upper Landau rim."""
    z = np.asarray(zeta, dtype=float)
    if np.any(np.isnan(z) | (z <= 0)):
        raise ValueError("zeta must be positive")
    out = np.empty(z.shape, dtype=complex)
    direct = z < 12
    t = z[direct]
    out[direct] = 2*t**2 * (1 + 1j*np.sqrt(np.pi)*t*wofz(t))
    # Compute the resonant imaginary part directly, even in the cold tail.
    u = z[~direct]
    inv = (0.5/u)/u
    term = np.ones_like(u)
    real = -term.copy()
    for j in range(1, 15):
        term *= (2*j+1)*inv
        real -= term
    imag = np.zeros_like(u)
    warm = u < 30
    imag[warm] = 2*np.sqrt(np.pi)*u[warm]**3*np.exp(-u[warm]**2)
    out[~direct] = real + 1j*imag
    return out[()] if out.ndim == 0 else out


def equilibrium(x, gap):
    """Return a=k_A^2, k_parallel, T_parallel/(m_e*v_A0^2)."""
    if not np.isfinite(gap) or gap > 1:
        raise ValueError("gap must be finite and <= 1")
    s = np.clip(np.asarray(x, dtype=float)/X_RIGHT, -1., 1.)
    h = s*(15-10*s*s+3*s**4)/8
    return 1-0.32*h+0.06*h*h, 1+0.05*h, (1-gap)*(1-s*s)**2


def slab_many(x, gap):
    """Vectorized kinetic slab with b along the first array axis."""
    a, k, temp = equilibrium(x, gap)
    bz = k/K_T
    b = np.stack((np.sqrt(1-bz*bz), bz))
    speed = k*np.sqrt(2*temp)
    zeta = np.divide(1., speed, out=np.full_like(speed, np.inf), where=speed > 0)
    return a, b, a*parallel_response(zeta)/D_REF**2


def slab(x, gap):
    return slab_many(x, gap)


def blocks(a, b, q):
    """Tangential Maxwell blocks for one point, E'=iDv, v'=iGE."""
    return (np.diag([1., 1-K_T**2/a]),
            a*np.eye(2)+(q-a)*np.outer(b, b)-np.diag([K_T**2, 0.]))


def radial_flux(state):
    """Cycle averaged radial flux in units E_ref^2/(mu0*v_A0)."""
    u = np.asarray(state)
    return 0.5*np.real(np.sum(u[:2].conj()*u[2:], axis=0))


def fluid_omega(kx, kt_perp, kpar, va, de2, rho2):
    p2 = kx*kx + kt_perp*kt_perp
    return abs(kpar)*va*np.sqrt((1+rho2*p2)/(1+de2*p2))


def normal_roots_squared(a, kpar, q):
    """Ordinary and extraordinary k_x^2, including transverse cutoff."""
    return a-K_T**2, q*(1-kpar**2/a)-(K_T**2-kpar**2)


def scaled_resonance_slope():
    """Derivative of k_parallel^2/a at zero, in inverse length units."""
    return (0.32+2*0.05)*15/(8*X_RIGHT)


def layer_width(gap, skin=D_REF):
    """Cold-ion fluid Airy width about the continuum, for fixed nonzero gap."""
    if gap == 0 or skin <= 0:
        raise ValueError("the frozen fluid Airy scaling requires nonzero gap and positive skin")
    return (abs(gap)*skin**2/scaled_resonance_slope())**(1/3)


def symbolic_identities():
    """Symbolic residuals of the transverse Maxwell determinant and fluid slope."""
    import sympy as sy
    a, q, k, m, z, p, d, rho = sy.symbols("a q k m z p d rho", nonzero=True)
    # det(z I-DG); only b_y^2 and b_z^2 occur in this determinant.
    yy = a+(q-a)*(1-m**2/k**2)-k**2
    zz = a+(q-a)*m**2/k**2
    off2 = (q-a)**2*(1-m**2/k**2)*m**2/k**2
    dzz = 1-k**2/a
    determinant = (z-yy)*(z-dzz*zz)-dzz*off2
    factors = (z-a+k**2)*(z-q*(1-m**2/a)+k**2-m**2)
    f = (1+rho*p)/(1+d*p)
    return (sy.factor(determinant-factors),
            sy.factor(sy.diff(f,p)-(rho-d)/(1+d*p)**2))

