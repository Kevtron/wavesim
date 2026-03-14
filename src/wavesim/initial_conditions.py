from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from .grid import Grid


@dataclass
class InitialCondition:
    """Container for initial fields.

    For the classic wave equation we typically use:
    - u: displacement at t = 0
    - u_prev: displacement at t = -dt (for leapfrog) or velocity information
    Other models may ignore some entries.
    """

    u: np.ndarray
    u_prev: np.ndarray | None = None


def _xy_coordinates(grid: Grid) -> Tuple[np.ndarray, np.ndarray]:
    """Return 2D coordinate arrays (x, y) for interior points."""
    j = np.arange(grid.nx, dtype=float)
    i = np.arange(grid.ny, dtype=float)
    x = (j + 0.5) * grid.dx
    y = (i + 0.5) * grid.dy
    return np.meshgrid(x, y)


def gaussian_pulse(
    grid: Grid,
    amplitude: float = 1.0,
    x0: float | None = None,
    y0: float | None = None,
    sigma: float | None = None,
) -> InitialCondition:
    """Gaussian displacement pulse with zero initial velocity."""
    x, y = _xy_coordinates(grid)
    if x0 is None:
        x0 = 0.5 * grid.nx * grid.dx
    if y0 is None:
        y0 = 0.5 * grid.ny * grid.dy
    if sigma is None:
        sigma = 0.1 * min(grid.nx * grid.dx, grid.ny * grid.dy)

    r2 = (x - x0) ** 2 + (y - y0) ** 2
    interior = amplitude * np.exp(-r2 / (2.0 * sigma**2))

    u = grid.create_field()
    u_prev = grid.create_field()
    u[1:-1, 1:-1] = interior
    # Zero previous displacement (approximately zero initial velocity).
    return InitialCondition(u=u, u_prev=u_prev)


def plane_wave(
    grid: Grid,
    amplitude: float = 1.0,
    kx: float = 2.0 * np.pi,
    ky: float = 0.0,
    phase: float = 0.0,
    direction: int = 1,
) -> InitialCondition:
    """Plane wave pattern.

    We set u_t = 0 initially by taking u_prev = u; time evolution
    will then produce a standing wave unless the solver interprets
    u_prev differently. For many tests, the spatial pattern alone
    is what matters.
    """
    x, y = _xy_coordinates(grid)
    interior = amplitude * np.sin(kx * x + ky * y + phase)

    u = grid.create_field()
    u[1:-1, 1:-1] = interior

    # For a "traveling" wave you would offset in time using the dispersion
    # relation; here we simply mirror the pattern into u_prev.
    u_prev = u.copy()
    return InitialCondition(u=u, u_prev=u_prev)


def perpendicular_plane_waves(
    grid: Grid,
    amplitude_x: float = 1.0,
    amplitude_y: float = 1.0,
    kx: float = 2.0 * np.pi,
    ky: float = 2.0 * np.pi,
    phase_x: float = 0.0,
    phase_y: float = 0.0,
) -> InitialCondition:
    """Two plane waves with perpendicular wave vectors (one along x, one along y).

    u = amplitude_x * sin(kx * x + phase_x) + amplitude_y * sin(ky * y + phase_y).
    Zero initial velocity (u_prev = u for leapfrog).
    """
    x, y = _xy_coordinates(grid)
    interior = amplitude_x * np.sin(kx * x + phase_x) + amplitude_y * np.sin(
        ky * y + phase_y
    )

    u = grid.create_field()
    u[1:-1, 1:-1] = interior
    u_prev = u.copy()
    return InitialCondition(u=u, u_prev=u_prev)


def standing_wave(
    grid: Grid,
    amplitude: float = 1.0,
    nx_mode: int = 1,
    ny_mode: int = 1,
) -> InitialCondition:
    """Standing-wave mode for Dirichlet boundaries."""
    x, y = _xy_coordinates(grid)
    Lx = grid.nx * grid.dx
    Ly = grid.ny * grid.dy

    interior = amplitude * np.sin(np.pi * nx_mode * x / Lx) * np.sin(
        np.pi * ny_mode * y / Ly
    )

    u = grid.create_field()
    u_prev = grid.create_field()
    u[1:-1, 1:-1] = interior
    # Zero time derivative at t = 0.
    return InitialCondition(u=u, u_prev=u_prev)


def point_or_ring(
    grid: Grid,
    amplitude: float = 1.0,
    x0: float | None = None,
    y0: float | None = None,
    radius: float | None = None,
    thickness: float | None = None,
) -> InitialCondition:
    """Compact bump at a point or on a ring (annulus)."""
    x, y = _xy_coordinates(grid)
    if x0 is None:
        x0 = 0.5 * grid.nx * grid.dx
    if y0 is None:
        y0 = 0.5 * grid.ny * grid.dy

    if radius is None:
        # Pure point-like bump (spread over a couple of cells).
        r = np.sqrt((x - x0) ** 2 + (y - y0) ** 2)
        interior = amplitude * np.exp(-((r / (2.0 * grid.dx)) ** 2))
    else:
        if thickness is None:
            thickness = 0.5 * radius
        r = np.sqrt((x - x0) ** 2 + (y - y0) ** 2)
        interior = amplitude * np.exp(-((r - radius) ** 2) / (2.0 * thickness**2))

    u = grid.create_field()
    u_prev = grid.create_field()
    u[1:-1, 1:-1] = interior
    return InitialCondition(u=u, u_prev=u_prev)


def quiet(grid: Grid) -> InitialCondition:
    """Completely quiet initial state."""
    u = grid.create_field()
    u_prev = grid.create_field()
    return InitialCondition(u=u, u_prev=u_prev)


def get_initial_condition(
    name: str,
    grid: Grid,
    **kwargs,
) -> InitialCondition:
    """Factory for initial conditions by name."""
    registry: Dict[str, callable] = {
        "gaussian_pulse": gaussian_pulse,
        "plane_wave": plane_wave,
        "perpendicular_plane_waves": perpendicular_plane_waves,
        "standing_wave": standing_wave,
        "point": point_or_ring,
        "ring": point_or_ring,
        "quiet": quiet,
    }
    key = name.lower()
    if key not in registry:
        raise KeyError(f"Unknown initial condition: {name}")

    if key in ("point", "ring"):
        if key == "point":
            kwargs.setdefault("radius", None)
        else:
            if "radius" not in kwargs:
                kwargs["radius"] = 0.25 * min(grid.nx * grid.dx, grid.ny * grid.dy)
    return registry[key](grid=grid, **kwargs)

