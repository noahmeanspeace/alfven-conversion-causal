"""Integrate the unreduced four-field fluid equations on a shrinking inner interval."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import airy

from .model import K_T, equilibrium, scaled_resonance_slope


def fluid_inner_error(gap, width):
    """Compare b.v at 33 points with the homogeneous Ai prediction. Skin varies.

    Seed V and V_xi at the turn to leading order and set the outer drive to zero.
    The material pole is outside the test interval for the widths used here.
    """
    if gap == 0 or width <= 0:
        raise ValueError("requires a nonzero gap and positive width")
    slope = scaled_resonance_slope()
    skin2 = slope*width**3/abs(gap)
    sign = np.sign(gap)
    b0 = np.array([np.sqrt(1-K_T**-2),1/K_T])
    ai,aip,_,_ = airy(0)
    # Integrate (e/width, v) in the fixed physical basis.
    seed = np.r_[-1j*slope*aip*width*b0,ai*b0]
    def rhs(xi,y):
        a,m,temp = equilibrium(xi*width,gap)
        b=np.array([np.sqrt(1-(m/K_T)**2),m/K_T])
        denominator=m*m*temp-1
        if denominator*gap >= 0:
            raise ValueError("fluid material pole lies inside the integration interval")
        q=a/(skin2*denominator)
        dy_e=np.array([1,1-K_T*K_T/a])*y[2:]
        dy_v=width**2*((q-a)*b*(b@y[:2])+np.array([a-K_T**2,a])*y[:2])
        return 1j*np.r_[dy_e,dy_v]
    error=0.
    for side in [-1,1]:
        xi=np.linspace(0.,side,17)
        ivp=solve_ivp(rhs,(0.,side),seed,method="DOP853",rtol=2e-11,
                      atol=2e-13,t_eval=xi)
        if not ivp.success:
            raise RuntimeError(ivp.message)
        _,m,_=equilibrium(width*xi,gap)
        b=np.stack((np.sqrt(1-(m/K_T)**2),m/K_T))
        exact_profile=np.sum(b*ivp.y[2:],axis=0)
        error=max(error,np.max(abs(exact_profile-airy(-sign*xi)[0])))
    return float(error)

