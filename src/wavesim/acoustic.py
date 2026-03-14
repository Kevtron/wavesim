from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .grid import Grid, apply_boundary_conditions, interior_view


@dataclass
class AcousticState:
    """Simple acoustic wave model with pressure and velocities."""

    grid: Grid
    dt: float
    c: float  # sound speed
    rho: float  # density
    p: np.ndarray
    vx: np.ndarray
    vy: np.ndarray

    def step(self) -> None:
        g = self.grid

        apply_boundary_conditions(self.p, g)
        apply_boundary_conditions(self.vx, g)
        apply_boundary_conditions(self.vy, g)

        pi = interior_view(self.p)
        vx_i = interior_view(self.vx)
        vy_i = interior_view(self.vy)

        # Gradients of pressure.
        dp_dx = (self.p[1:-1, 2:] - self.p[1:-1, 0:-2]) / (2.0 * g.dx)
        dp_dy = (self.p[2:, 1:-1] - self.p[0:-2, 1:-1]) / (2.0 * g.dy)

        # Momentum equations.
        vx_i[...] = vx_i - self.dt / self.rho * dp_dx
        vy_i[...] = vy_i - self.dt / self.rho * dp_dy

        # Divergence of velocity.
        dvx_dx = (self.vx[1:-1, 2:] - self.vx[1:-1, 0:-2]) / (2.0 * g.dx)
        dvy_dy = (self.vy[2:, 1:-1] - self.vy[0:-2, 1:-1]) / (2.0 * g.dy)

        pi[...] = pi - self.dt * self.rho * self.c**2 * (dvx_dx + dvy_dy)

