"""Power in units of the incident fast-wave flux. Loss is electron field work."""

import numpy as np
from numpy.polynomial.legendre import leggauss


def particle_loss(solution, *, panels=32, order=16):
    """Independent Gauss-Legendre integration of Im(Q)|b·e|²/2 on a separate fixed mesh."""
    nodes, weights = leggauss(order)
    if panels < 1:
        raise ValueError("panels must be positive")
    edges = np.linspace(solution.mesh[0], solution.mesh[-1], panels+1)
    half = 0.5*np.diff(edges)
    mid = edges[:-1] + half
    x = mid[:, None] + half[:, None]*nodes
    density = solution.profile(x.ravel())["loss_density"].reshape(x.shape)
    return float(half @ (density @ weights))


def energy_ledger(solution, *, panels=32, order=16):
    """Outgoing powers are nonnegative. residual = incident - outgoing - particle_loss."""
    def power(mode, amplitude, outward):
        if mode.propagating:
            return float(outward*mode.flux*abs(amplitude)**2)
        return 0.

    left, right = solution.left, solution.right
    r_fast, r_extra = solution.left_amplitudes
    t_fast, t_extra = solution.right_amplitudes
    outgoing = dict(reflected_fast=power(left.fast, r_fast, -1),
                    transmitted_fast=power(right.fast, t_fast, 1),
                    converted_left=power(left.extraordinary, r_extra, -1),
                    converted_right=power(right.extraordinary, t_extra, 1))
    electron = particle_loss(solution, panels=panels, order=order)
    incident = left.incident.flux
    if solution.incident_port == "right":
        incident = -right.incident.flux
        outgoing = dict(reflected_shear=outgoing["converted_right"],
                        transmitted_shear=outgoing["converted_left"],
                        converted_left=outgoing["reflected_fast"],
                        converted_right=outgoing["transmitted_fast"])
    return dict(incident=incident, **outgoing, particle_loss=electron,
                residual=incident-sum(outgoing.values())-electron)


def two_port_balance(left_drive, right_drive):
    """Return the port S matrix and the electron-work Hermitian form.

    Index order in both forms is (left fast, right shear). For incident
    amplitudes c the integrated electron work is real(c^H W c).
    """
    if (left_drive.incident_port,right_drive.incident_port)!=("left","right") or left_drive.gap!=right_drive.gap:
        raise ValueError("supply both unit drives of the same slab, left first")
    solutions=(left_drive,right_drive)
    scattering=np.array([[s.left_amplitudes[0],s.right_amplitudes[1]]
                         for s in solutions]).T
    nodes,weights=leggauss(16)
    edges=np.linspace(left_drive.mesh[0],left_drive.mesh[-1],33)
    radius=np.diff(edges)/2
    x=(edges[:-1,None]+radius[:,None]*(1+nodes)).ravel()
    profiles=[s.profile(x) for s in solutions]
    fields=np.stack([p["E_parallel"] for p in profiles],axis=1)
    measure=(radius[:,None]*weights).ravel()*profiles[0]["Q"].imag/2
    return scattering,fields.conj().T@(measure[:,None]*fields)
