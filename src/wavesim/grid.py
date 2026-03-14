from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Tuple

import numpy as np


class BoundaryType(Enum):
    """Types of boundary conditions supported by the grid."""

    DIRICHLET = auto()
    NEUMANN = auto()
    PERIODIC = auto()
    SPONGE = auto()
    MUR = auto()


@dataclass
class Grid:
    """2D Cartesian grid with one layer of ghost cells on each side.

    The physical domain has nx × ny cells with spacing dx, dy.
    Arrays are stored with shape (ny + 2, nx + 2) so index 1:-1, 1:-1
    corresponds to interior cells.
    """

    nx: int
    ny: int
    dx: float
    dy: float
    c: float  # wave speed used for CFL checks / Mur BC

    bc_left: BoundaryType = BoundaryType.DIRICHLET
    bc_right: BoundaryType = BoundaryType.DIRICHLET
    bc_bottom: BoundaryType = BoundaryType.DIRICHLET
    bc_top: BoundaryType = BoundaryType.DIRICHLET

    sponge_thickness: int = 8
    sponge_max_damping: float = 0.1

    def shape_with_ghosts(self) -> Tuple[int, int]:
        return self.ny + 2, self.nx + 2

    def interior_slices(self) -> Tuple[slice, slice]:
        return slice(1, self.ny + 1), slice(1, self.nx + 1)

    def create_field(self, fill: float = 0.0) -> np.ndarray:
        """Allocate a scalar field including ghost cells."""
        return np.full(self.shape_with_ghosts(), fill, dtype=float)

    def create_sponge_mask(self) -> np.ndarray:
        """Create a multiplicative sponge mask in the interior (no ghosts).

        Values are 1 in the unaffected interior and < 1 within a strip of
        sponge_thickness cells near each boundary, tapered smoothly.
        The caller is expected to apply this to interior values each step, e.g.:

            u[1:-1, 1:-1] *= mask
        """
        mask = np.ones((self.ny, self.nx), dtype=float)
        t = self.sponge_thickness
        if t <= 0:
            return mask

        def ramp(n: int) -> np.ndarray:
            idx = np.arange(n, dtype=float)
            return (idx + 1) / n

        d = self.sponge_max_damping
        left_ramp = 1.0 - d * ramp(min(t, self.nx))[:, None]
        right_ramp = 1.0 - d * ramp(min(t, self.nx))[::-1][:, None]
        bottom_ramp = 1.0 - d * ramp(min(t, self.ny))[None, :]
        top_ramp = 1.0 - d * ramp(min(t, self.ny))[None, ::-1]

        # Apply horizontal ramps.
        if self.nx > 0:
            width = min(t, self.nx)
            mask[:, :width] *= left_ramp.T
            mask[:, -width:] *= right_ramp.T

        # Apply vertical ramps.
        if self.ny > 0:
            height = min(t, self.ny)
            mask[:height, :] *= bottom_ramp
            mask[-height:, :] *= top_ramp

        return mask


def apply_boundary_conditions(
    u: np.ndarray,
    grid: Grid,
    u_prev: np.ndarray | None = None,
    dt: float | None = None,
) -> None:
    """Apply boundary conditions to scalar field u (in-place).

    Parameters
    ----------
    u:
        Array with shape (ny + 2, nx + 2) including ghost cells.
    grid:
        Grid describing geometry and BC types.
    u_prev:
        Previous-time field, required only for MUR boundaries.
    dt:
        Time step, required only for MUR boundaries.
    """
    ny_g, nx_g = u.shape
    assert ny_g == grid.ny + 2 and nx_g == grid.nx + 2

    # Convenience aliases.
    i0, i1 = 0, grid.ny + 1
    j0, j1 = 0, grid.nx + 1

    # Left/right boundaries (columns).
    _apply_bc_on_edge(
        u=u,
        grid=grid,
        side="left",
        bc_type=grid.bc_left,
        u_prev=u_prev,
        dt=dt,
        i_slice=slice(1, grid.ny + 1),
        j_ghost=j0,
        j_interior=j0 + 1,
        normal_spacing=grid.dx,
    )
    _apply_bc_on_edge(
        u=u,
        grid=grid,
        side="right",
        bc_type=grid.bc_right,
        u_prev=u_prev,
        dt=dt,
        i_slice=slice(1, grid.ny + 1),
        j_ghost=j1,
        j_interior=j1 - 1,
        normal_spacing=grid.dx,
    )

    # Bottom/top boundaries (rows).
    _apply_bc_on_edge(
        u=u,
        grid=grid,
        side="bottom",
        bc_type=grid.bc_bottom,
        u_prev=u_prev,
        dt=dt,
        i_slice=i0,
        j_ghost=slice(1, grid.nx + 1),
        j_interior=slice(1, grid.nx + 1),
        normal_spacing=grid.dy,
    )
    _apply_bc_on_edge(
        u=u,
        grid=grid,
        side="top",
        bc_type=grid.bc_top,
        u_prev=u_prev,
        dt=dt,
        i_slice=i1,
        j_ghost=slice(1, grid.nx + 1),
        j_interior=slice(1, grid.nx + 1),
        normal_spacing=grid.dy,
    )


def _apply_bc_on_edge(
    u: np.ndarray,
    grid: Grid,
    side: str,
    bc_type: BoundaryType,
    u_prev: np.ndarray | None,
    dt: float | None,
    i_slice,
    j_ghost,
    j_interior,
    normal_spacing: float,
) -> None:
    """Apply a single-edge boundary condition.

    The indexing parameters (i_slice, j_ghost, j_interior) define which
    ghost line and interior line are being operated on. For left/right
    edges, i_slice is a slice and j_* are ints; for bottom/top edges it
    is the other way around.
    """
    # Utility views for ghost/int lines.
    ghost = u[i_slice, j_ghost]
    interior = u[i_slice, j_interior]

    if bc_type == BoundaryType.DIRICHLET:
        ghost[...] = 0.0
    elif bc_type == BoundaryType.NEUMANN:
        ghost[...] = interior
    elif bc_type == BoundaryType.PERIODIC:
        if side == "left":
            # Copy from last interior column.
            ghost[...] = u[i_slice, -2]
        elif side == "right":
            # Copy from first interior column.
            ghost[...] = u[i_slice, 1]
        elif side == "bottom":
            ghost[...] = u[-2, j_interior]
        elif side == "top":
            ghost[...] = u[1, j_interior]
        else:
            raise ValueError(f"Unknown side for periodic BC: {side}")
    elif bc_type == BoundaryType.SPONGE:
        # Sponge is implemented in the interior via a mask, but keep ghosts
        # consistent with zero-gradient to avoid artificial reflections.
        ghost[...] = interior
    elif bc_type == BoundaryType.MUR:
        # First-order Mur absorbing boundary condition for outgoing waves.
        if u_prev is None or dt is None:
            raise ValueError("Mur boundary requires u_prev and dt.")
        c = grid.c
        r = c * dt / normal_spacing
        if r <= 0.0 or r >= 1.0:
            # Outside CFL; fall back to simple zero-gradient.
            ghost[...] = interior
            return

        prev_ghost = u_prev[i_slice, j_ghost]
        prev_interior = u_prev[i_slice, j_interior]
        # Discrete Mur: u_0^{n+1} = u_1^{n} + ( (r-1)/(r+1) ) (u_1^{n+1} - u_0^{n})
        coef = (r - 1.0) / (r + 1.0)
        ghost[...] = prev_interior + coef * (interior - prev_ghost)
    else:
        raise ValueError(f"Unsupported BoundaryType: {bc_type}")


def interior_view(u: np.ndarray) -> np.ndarray:
    """Return a view of the interior (no ghost cells)."""
    return u[1:-1, 1:-1]

