from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .grid import Grid, apply_boundary_conditions, interior_view


@dataclass
class ShallowWaterState:
    """Very simple linearized shallow-water model on an f=0 plane.

    State variables:
    - eta: free-surface height perturbation
    - u, v: depth-averaged velocities in x and y
    """

    grid: Grid
    dt: float
    g: float  # gravitational acceleration
    H: float  # mean depth
    eta: np.ndarray
    u: np.ndarray
    v: np.ndarray

    def step(self) -> None:
        """Advance the shallow-water system one time step."""
        g = self.grid

        # Apply BCs on height (and simple zero-gradient for velocities).
        apply_boundary_conditions(self.eta, g)
        apply_boundary_conditions(self.u, g)
        apply_boundary_conditions(self.v, g)

        eta_i = interior_view(self.eta)
        u_i = interior_view(self.u)
        v_i = interior_view(self.v)

        # Compute gradients of eta.
        deta_dx = (self.eta[1:-1, 2:] - self.eta[1:-1, 0:-2]) / (2.0 * g.dx)
        deta_dy = (self.eta[2:, 1:-1] - self.eta[0:-2, 1:-1]) / (2.0 * g.dy)

        # Update velocities.
        u_i[...] = u_i - self.dt * self.g * deta_dx
        v_i[...] = v_i - self.dt * self.g * deta_dy

        # Divergence of velocity.
        du_dx = (self.u[1:-1, 2:] - self.u[1:-1, 0:-2]) / (2.0 * g.dx)
        dv_dy = (self.v[2:, 1:-1] - self.v[0:-2, 1:-1]) / (2.0 * g.dy)

        # Update free-surface height.
        eta_i[...] = eta_i - self.dt * self.H * (du_dx + dv_dy)

