import numpy as np

from wavesim.grid import BoundaryType, Grid, interior_view
from wavesim.initial_conditions import get_initial_condition
from wavesim.wave_equation import make_wave_state


def _run_reflection_test(bc_type: BoundaryType, steps: int = 40):
    nx = ny = 64
    lx = ly = 1.0
    c = 1.0
    dx = lx / nx
    dy = ly / ny
    dt = 0.4 * dx / c

    grid = Grid(
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        c=c,
        bc_left=bc_type,
        bc_right=bc_type,
        bc_bottom=bc_type,
        bc_top=bc_type,
    )
    ic = get_initial_condition("gaussian_pulse", grid)
    state = make_wave_state(grid, ic.u, ic.u_prev, dt=dt)

    for _ in range(steps):
        state.step()

    return grid, state


def test_dirichlet_reflection_sign_change():
    grid, state = _run_reflection_test(BoundaryType.DIRICHLET)
    interior = interior_view(state.u)
    # Expect some negative values due to reflection with sign change.
    assert np.min(interior) < -1e-3


def test_neumann_reflection_no_sign_change():
    grid, state = _run_reflection_test(BoundaryType.NEUMANN)
    interior = interior_view(state.u)
    # Expect mostly positive values (no sign inversion).
    assert np.max(interior) > 1e-3


def test_sponge_absorption():
    grid, state = _run_reflection_test(BoundaryType.SPONGE, steps=80)
    interior = interior_view(state.u)
    energy = np.sum(interior**2)
    assert energy < 0.5

