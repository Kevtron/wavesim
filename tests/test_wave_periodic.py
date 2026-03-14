import numpy as np

from wavesim.grid import BoundaryType, Grid, interior_view
from wavesim.initial_conditions import get_initial_condition
from wavesim.wave_equation import make_wave_state


def test_periodic_gaussian_round_trip():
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
        bc_left=BoundaryType.PERIODIC,
        bc_right=BoundaryType.PERIODIC,
        bc_bottom=BoundaryType.PERIODIC,
        bc_top=BoundaryType.PERIODIC,
    )

    ic = get_initial_condition("gaussian_pulse", grid)
    state = make_wave_state(grid, ic.u, ic.u_prev, dt=dt)

    initial = interior_view(state.u).copy()

    n_steps = 50
    for _ in range(n_steps):
        state.step()

    final = interior_view(state.u)
    rel_error = np.linalg.norm(final - initial) / np.linalg.norm(initial)
    assert rel_error < 0.5

