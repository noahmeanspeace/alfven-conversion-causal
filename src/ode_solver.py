"""Global Maxwell scattering by real-split collocation, plus a separate local Airy IVP."""

from dataclasses import dataclass

from mpmath import mp
import numpy as np
from scipy.integrate import solve_bvp, solve_ivp
from . import model


def _scale():
    return np.array([1., 1., model.D_REF, model.D_REF])


def _pack(u):
    return np.concatenate((u.real, u.imag))


def _unpack(y):
    return y[:4] + 1j*y[4:]


def _real_jacobian(m):
    return np.concatenate((np.concatenate((m.real, -m.imag), axis=1),
                           np.concatenate((m.imag, m.real), axis=1)))


@dataclass(frozen=True)
class Mode:
    branch: str
    kx: complex
    state: np.ndarray

    @property
    def propagating(self):
        return self.kx.imag == 0

    @property
    def flux(self):
        return float(model.radial_flux(self.state))


@dataclass(frozen=True)
class Lead:
    """fast and extraordinary are outward or decaying modes at this reference plane."""

    incident: Mode
    growing: Mode
    fast: Mode
    extraordinary: Mode

    def projection(self):
        """Map scaled fields to incident, growing, outward fast and extraordinary amplitudes."""
        basis = np.column_stack([mode.state for mode in
                                 (self.incident, self.growing, self.fast, self.extraordinary)])
        return np.linalg.inv(_scale()[:, None]*basis)


def lead_modes(side, gap):
    """Cold-lead eigensystem. Open modes have |flux|=1, closed modes have |e|=1."""
    if side not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")
    x, outward = (model.X_LEFT, -1) if side == "left" else (model.X_RIGHT, 1)
    a, b, q = model.slab(x, gap)
    if q.imag != 0:
        raise ValueError("lead must be lossless")
    # Resolve the small ordinary eigenvalue in the presence of |Q| of order
    # d_ref^-2. Build the cold operator before rounding the rank-one coupling.
    ctx = mp.clone()
    ctx.dps = 45
    aa, kt, qq = (ctx.mpf(float(z)) for z in (a, model.K_T, np.real(q)))
    by, bz = (ctx.mpf(float(z)) for z in b)
    m = ctx.matrix(4)
    m[0, 2], m[1, 3] = 1, 1-kt**2/aa
    m[2, 0] = aa-kt**2+(qq-aa)*by**2
    m[2, 1] = m[3, 0] = (qq-aa)*by*bz
    m[3, 1] = aa+(qq-aa)*bz**2
    roots, vectors = ctx.eig(m)
    k = np.array(list(map(complex, roots)))
    v = np.asarray(vectors.tolist(), dtype=complex)
    root_tol = 100*np.finfo(float).eps*np.max(abs(k))
    positive = np.flatnonzero((k.real > root_tol) & (abs(k.imag) < root_tol))
    decaying_right = np.flatnonzero((k.imag > root_tol) & (abs(k.real) < root_tol))
    if len(positive) != 1 or len(decaying_right) != 1:
        raise ValueError("expected one open and one closed cold-lead branch")

    # The ordinary electric polarization is perpendicular to b. Use the numerical
    # eigenvectors to identify it, independently of any normal-root formula.
    candidates = [positive[0], decaying_right[0]]
    alignment = [abs(b@v[:2, i])/np.linalg.norm(v[:2, i]) for i in candidates]
    ordinary = candidates[np.argmin(alignment)]
    outgoing = {}
    for i in candidates:
        open_mode = i == positive[0]
        branch = "fast" if i == ordinary else "extraordinary"
        u = v[:, i].copy()
        # Fix modal phase: negative real Ey for fast, positive real Ey otherwise.
        u *= (-1 if branch == "fast" else 1)*np.conj(u[0])/abs(u[0])
        # Real coefficients yield exactly real open states; the closed solution
        # has real electric and purely imaginary magnetic components in this gauge.
        if open_mode:
            kx = complex(k[i].real)
            u = u.real.astype(complex)
            u /= np.sqrt(abs(model.radial_flux(u)))
        else:
            kx = complex(0., k[i].imag)
            u = np.r_[u[:2].real, 1j*u[2:].imag]
            u /= np.linalg.norm(u[:2])

        positive_mode = Mode(branch, kx, u)
        negative_mode = Mode(branch, -kx, np.r_[u[:2], -u[2:]])
        if open_mode:
            if outward*positive_mode.flux > 0:
                outgoing[branch], incident = positive_mode, negative_mode
            else:
                outgoing[branch], incident = negative_mode, positive_mode
        elif outward > 0:
            outgoing[branch], growing = positive_mode, negative_mode
        else:
            outgoing[branch], growing = negative_mode, positive_mode
    expected = "fast" if side == "left" else "extraordinary"
    if incident.branch != expected:
        raise ValueError(f"unexpected incident branch at the {side} lead")
    return Lead(incident, growing, outgoing["fast"], outgoing["extraordinary"])


@dataclass(frozen=True)
class SlabSolution:
    """Port amplitudes use (fast, extraordinary) order at each reference plane."""

    gap: float
    incident_port: str
    mesh: np.ndarray
    left: Lead
    right: Lead
    left_amplitudes: np.ndarray
    right_amplitudes: np.ndarray
    max_rms_residual: float
    _interpolant: object

    def state(self, x):
        """Physical (Ey, Ez, hz, -hy), shape (4,) or (4, n) in input order."""
        x = np.asarray(x, dtype=float)
        if x.ndim > 1 or not np.all(np.isfinite(x)):
            raise ValueError("x must be a finite scalar or one-dimensional array")
        if np.any((x < self.mesh[0]) | (x > self.mesh[-1])):
            raise ValueError("x is outside the solved slab")
        u = _unpack(self._interpolant(np.atleast_1d(x)))/_scale()[:, None]
        return u[:, 0] if x.ndim == 0 else u

    def profile(self, x=None):
        """Plotting arrays. e, v and b have shape (2,n), U has shape (4,n)."""
        if x is None:
            x = np.linspace(self.mesh[0], self.mesh[-1], 401)
        x = np.atleast_1d(np.asarray(x, dtype=float))
        u = self.state(x)
        a, b, q = model.slab_many(x, self.gap)
        parallel = np.sum(b*u[:2], axis=0)
        return dict(x=x, a=a, b=b, Q=q, U=u, e=u[:2], v=u[2:],
                    E_parallel=parallel, flux=model.radial_flux(u),
                    loss_density=0.5*q.imag*abs(parallel)**2)


def solve_slab(gap, *, incident_port="left", tol=1e-8, mesh_points=161, max_nodes=12000):
    """Unit flux from the selected open port, with exact exterior radiation conditions.

    Solve for real and imaginary parts of (e, d_ref*v) by adaptive global
    Lobatto collocation. The solver returns physical fields on [X_LEFT, X_RIGHT].
    """
    if mesh_points < 2 or max_nodes < mesh_points:
        raise ValueError("require 2 <= mesh_points <= max_nodes")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")
    if incident_port not in ("left","right"):
        raise ValueError("incident_port must be left or right")
    left, right = lead_modes("left", gap), lead_modes("right", gap)
    lp, rp = left.projection(), right.projection()

    def operator(x):
        a, b, q = model.slab_many(x, gap)
        m = np.zeros((4, 4, x.size), complex)
        m[0, 2] = 1/model.D_REF
        m[1, 3] = (1-model.K_T**2/a)/model.D_REF
        g = a*np.eye(2)[:, :, None] + (q-a)*b[:, None, :]*b[None, :, :]
        g[0, 0] -= model.K_T**2
        m[2:, :2] = model.D_REF*g
        return 1j*m

    def rhs(x, y):
        return _pack(np.einsum("ijn,jn->in", operator(x), _unpack(y)))

    def jac(x, y):
        return _real_jacobian(operator(x))

    def boundary(u, v):
        return _pack(np.r_[lp[:2]@_unpack(u)-[float(incident_port=="left"),0.],
                           rp[:2]@_unpack(v)-[float(incident_port=="right"),0.]])

    zero = np.zeros((2, 4))
    boundary_left = _real_jacobian(np.vstack((lp[:2], zero)))
    boundary_right = _real_jacobian(np.vstack((zero, rp[:2])))
    mesh = np.linspace(model.X_LEFT, model.X_RIGHT, mesh_points)
    sol = solve_bvp(rhs, boundary, mesh, np.zeros((8, mesh_points)), tol=tol,
                    bc_tol=min(1e-11, tol), max_nodes=max_nodes, fun_jac=jac,
                    bc_jac=lambda u, v: (boundary_left, boundary_right))
    if not sol.success:
        raise RuntimeError(f"slab collocation failed on {sol.x.size} nodes: {sol.message}")
    return SlabSolution(gap, incident_port, sol.x, left, right, lp[2:]@_unpack(sol.y[:, 0]),
                        rp[2:]@_unpack(sol.y[:, -1]), float(np.max(sol.rms_residuals)),
                        sol.sol)


def airy_ivp(x, coefficient=1., *, initial=(1., 0.), forcing=0., rtol=2e-13):
    """Direct scaled IVP y'' = coefficient*x*y + forcing. Supply (y,y') at zero.

    Return (y,y') along the real x axis. This IVP uses no Airy functions.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim > 1 or not np.all(np.isfinite(x)):
        raise ValueError("x must be a finite scalar or one-dimensional array")
    xp = np.atleast_1d(x)
    seed = np.asarray(initial, dtype=complex)
    if seed.shape != (2,):
        raise ValueError("initial must contain y(0) and y'(0)")
    values = np.empty((2, xp.size), complex)
    values[:, xp == 0] = seed[:, None]

    def ode(t, u):
        return (u[1], coefficient*t*u[0]+forcing)

    for sign in (-1, 1):
        mask = sign*xp > 0
        if np.any(mask):
            end = sign*np.max(sign*xp[mask])
            sol = solve_ivp(ode, (0., end), seed, method="DOP853", rtol=rtol,
                            atol=rtol*0.01, dense_output=True)
            if not sol.success:
                raise RuntimeError(sol.message)
            values[:, mask] = sol.sol(xp[mask])
    return values[:, 0] if x.ndim == 0 else values
