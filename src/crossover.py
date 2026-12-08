"""Consequences of the resonant fluid material pole, prior to kinetic closure."""
import mpmath as mp


def central_perp_squared(gap, frequency):
    """d_e0^2 * k_perp^2, at x=0; frequency is normalized to real resonance."""
    detuning = (frequency-1)*(frequency+1)
    if gap+detuning == 0:
        raise ValueError("longitudinal material pole or indeterminate dispersion")
    return -detuning/(gap+detuning)


def driven_layer(z, gap_sign, drive=1):
    """No growing or incident free wave, y''-zy=drive (mpmath precision)."""
    if gap_sign not in (-1, 1):
        raise ValueError("gap_sign must be +/-1")
    return -mp.pi*drive*(mp.scorergi(z)-1j*gap_sign*mp.airyai(z))

