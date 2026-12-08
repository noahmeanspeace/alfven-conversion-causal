import numpy as np
import pytest

from src.collocation_check import gauss_scatter, lead_mode
from src.model import X_LEFT
from src.energy_ledger import energy_ledger
from src.fluid_check import fluid_inner_error
from src.ode_solver import solve_slab


@pytest.mark.parametrize("gap", [-.3,-1e-4,0.,1e-4,.3])
def test_independent_kinetic_grids_and_port_polarizations(gap):
    solution=solve_slab(gap)
    check=gauss_scatter(gap,512)
    primary=solution.state(check.x).T
    # Remove only the arbitrary unit phase of the incident polarization.
    phase=np.vdot(solution.left.incident.state,lead_mode(X_LEFT,gap,0,1))
    phase/=abs(phase)
    relative=np.max(abs(check.states-phase*primary),axis=0)/np.max(abs(primary),axis=0)
    assert max(relative) < 2e-8
    ledger=energy_ledger(solution)
    assert abs(ledger["reflected_fast"]-check.reflected) < 3e-11
    assert abs(ledger["converted_right"]-check.converted) < 1e-11
    assert abs(ledger["particle_loss"]-check.electron) < 3e-11
    assert abs(ledger["residual"]) < 1e-10


@pytest.mark.parametrize("gap",[-.3,.3,-1e-4,1e-4])
def test_full_fluid_inner_reduction_error_order(gap):
    errors=[fluid_inner_error(gap,abs(gap)*h) for h in [.0004,.0002,.0001]]
    assert np.max(np.array(errors[1:])/errors[:-1]) < .53
    assert errors[-1] < 3e-4

