from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .grid import BoundaryType, Grid, apply_boundary_conditions, interior_view


@dataclass
class WaveState:
    """State for the 2D wave equation using leapfrog in time."""

    grid: Grid
    dt: float
    u: np.ndarray
    u_prev: np.ndarray

    def step(self) -> None:
        """Advance the solution by one time step in-place."""
        g = self.grid
        ny, nx = g.ny, g.nx

        # Allocate next-time array.
        u_next = g.create_field()

        u = self.u
        u_prev = self.u_prev

        # Apply boundary conditions on current field before computing Laplacian.
        apply_boundary_conditions(u, g, u_prev=u_prev, dt=self.dt)

        ui = interior_view(u)
        ui_prev = interior_view(u_prev)
        unext_i = interior_view(u_next)

        lap = _laplacian_2d(u, g.dx, g.dy)

        c2 = g.c**2
        dt2 = self.dt**2

        # Standard second-order centered (leapfrog) update:
        # u^{n+1} = 2 u^n - u^{n-1} + c^2 dt^2 Lap(u^n)
        unext_i[...] = 2.0 * ui - ui_prev + c2 * dt2 * lap

        # Rotate time levels.
        self.u_prev = self.u
        self.u = u_next


def _laplacian_2d(u: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Compute 2D Laplacian on interior points using ghost cells."""
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)

    center = u[1:-1, 1:-1]
    left = u[1:-1, 0:-2]
    right = u[1:-1, 2:]
    bottom = u[0:-2, 1:-1]
    top = u[2:, 1:-1]

    return (left - 2.0 * center + right) * inv_dx2 + (
        bottom - 2.0 * center + top
    ) * inv_dy2


def make_wave_state(
    grid: Grid,
    u0: np.ndarray,
    u_prev0: np.ndarray | None,
    dt: float,
) -> WaveState:
    """Create a WaveState ensuring shapes and CFL condition are reasonable."""
    ny_g, nx_g = grid.shape_with_ghosts()
    if u0.shape != (ny_g, nx_g):
        raise ValueError(f"u0 shape {u0.shape} does not match grid {ny_g, nx_g}")
    if u_prev0 is None:
        u_prev0 = u0.copy()
    elif u_prev0.shape != (ny_g, nx_g):
        raise ValueError(
            f"u_prev0 shape {u_prev0.shape} does not match grid {ny_g, nx_g}"
        )

    # Simple CFL check (conservative).
    c = grid.c
    dx_min = min(grid.dx, grid.dy)
    cfl = c * dt / dx_min
    if cfl >= 1.0:
        raise ValueError(
            f"Unstable time step: CFL={cfl:.3f} (must be < 1). "
            "Reduce dt or increase spatial resolution."
        )

    return WaveState(grid=grid, dt=dt, u=u0.copy(), u_prev=u_prev0.copy())

