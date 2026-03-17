"""Config-driven simulation API for wavesim.

Provides create_simulation(config) and run_simulation(config, max_frames)
for use by both the CLI and UI layers.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

import numpy as np

from .grid import BoundaryType, Grid, interior_view
from .initial_conditions import get_initial_condition
from .wave_equation import make_wave_state
from .shallow_water import ShallowWaterState
from .acoustic import AcousticState


def boundary_type_from_string(name: str) -> BoundaryType:
    """Convert boundary condition name to BoundaryType enum."""
    mapping = {
        "dirichlet": BoundaryType.DIRICHLET,
        "neumann": BoundaryType.NEUMANN,
        "periodic": BoundaryType.PERIODIC,
        "sponge": BoundaryType.SPONGE,
        "mur": BoundaryType.MUR,
    }
    key = name.lower()
    if key not in mapping:
        raise ValueError(f"Unknown boundary condition: {name}")
    return mapping[key]


@dataclass
class SimConfig:
    """Configuration for a wave simulation."""

    model: str = "wave"
    bc: str = "dirichlet"
    nx: int = 200
    ny: int = 200
    lx: float = 1.0
    ly: float = 1.0
    c: float = 1.0
    dt: float = 0.002
    ic: str = "gaussian_pulse"
    ic_kwargs: dict[str, Any] = field(default_factory=dict)
    # Model-specific (optional overrides)
    g: float = 9.81  # shallow water
    H: float = 1.0  # shallow water
    rho: float = 1.0  # acoustic


@dataclass
class Simulation:
    """Unified simulation handle with consistent interface across models."""

    grid: Grid
    state: Any
    get_display_field: Callable[[], np.ndarray]
    sponge_mask: np.ndarray | None
    lx: float
    ly: float

    def step(self) -> None:
        """Advance the solution by one time step."""
        self.state.step()
        if self.sponge_mask is not None and hasattr(self.state, "u"):
            interior = interior_view(self.state.u)
            interior *= self.sponge_mask


def create_simulation(config: SimConfig) -> Simulation:
    """Create a simulation from config. Returns a Simulation with consistent interface."""
    dx = config.lx / config.nx
    dy = config.ly / config.ny
    bc_type = boundary_type_from_string(config.bc)

    grid = Grid(
        nx=config.nx,
        ny=config.ny,
        dx=dx,
        dy=dy,
        c=config.c,
        bc_left=bc_type,
        bc_right=bc_type,
        bc_bottom=bc_type,
        bc_top=bc_type,
    )

    ic = get_initial_condition(config.ic, grid, **config.ic_kwargs)
    sponge_mask = grid.create_sponge_mask() if bc_type == BoundaryType.SPONGE else None

    if config.model == "wave":
        state = make_wave_state(grid, ic.u, ic.u_prev, dt=config.dt)
        get_display_field = lambda: state.u
    elif config.model == "shallow":
        eta = ic.u.copy()
        u = grid.create_field()
        v = grid.create_field()
        state = ShallowWaterState(
            grid=grid,
            dt=config.dt,
            g=config.g,
            H=config.H,
            eta=eta,
            u=u,
            v=v,
        )
        get_display_field = lambda: state.eta
    elif config.model == "acoustic":
        p = ic.u.copy()
        vx = grid.create_field()
        vy = grid.create_field()
        state = AcousticState(
            grid=grid,
            dt=config.dt,
            c=config.c,
            rho=config.rho,
            p=p,
            vx=vx,
            vy=vy,
        )
        get_display_field = lambda: state.p
    else:
        raise ValueError(f"Unknown model: {config.model}")

    return Simulation(
        grid=grid,
        state=state,
        get_display_field=get_display_field,
        sponge_mask=sponge_mask,
        lx=config.lx,
        ly=config.ly,
    )


def run_simulation(
    config: SimConfig,
    max_frames: int,
    callback: Callable[[int, np.ndarray], None] | None = None,
) -> list[np.ndarray]:
    """Run simulation for max_frames steps. Returns list of interior field arrays.

    If callback is provided, it is called each step with (frame_index, field_array).
    """
    sim = create_simulation(config)
    frames: list[np.ndarray] = []

    for k in range(max_frames):
        interior = interior_view(sim.get_display_field()).copy()
        frames.append(interior)
        if callback:
            callback(k, interior)
        sim.step()

    return frames


def run_simulation_to_video(
    config: SimConfig,
    max_frames: int,
    output_path: str | None = None,
    video_format: str = "mp4",
) -> str:
    """Run simulation and encode frames to video. Returns path to video file."""
    try:
        import imageio
    except ImportError:
        raise ImportError(
            "imageio is required for video output. Install with: pip install imageio[ffmpeg]"
        )

    if output_path is None:
        suffix = ".mp4" if video_format == "mp4" else ".gif"
        fd, output_path = tempfile.mkstemp(suffix=suffix)
        os.close(fd)

    sim = create_simulation(config)
    writer = imageio.get_writer(output_path, fps=50)

    for _ in range(max_frames):
        interior = interior_view(sim.get_display_field())
        # Normalize to 0-255 for video (RdBu_r style: -1->blue, +1->red)
        normalized = np.clip((interior + 1.0) / 2.0 * 255, 0, 255).astype(np.uint8)
        frame = np.stack([normalized, normalized, normalized], axis=-1)
        writer.append_data(frame)
        sim.step()

    writer.close()
    return output_path
