from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Callable, Dict

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

from .grid import BoundaryType, Grid, interior_view
from .initial_conditions import get_initial_condition
from .wave_equation import make_wave_state
from .shallow_water import ShallowWaterState
from .acoustic import AcousticState


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2D wave simulations.")
    parser.add_argument(
        "--model",
        choices=["wave", "shallow", "acoustic"],
        default="wave",
        help="Wave model to run: wave, shallow, or acoustic.",
    )
    parser.add_argument(
        "--nx", type=int, default=200, help="Number of grid points in x-direction."
    )
    parser.add_argument(
        "--ny", type=int, default=200, help="Number of grid points in y-direction."
    )
    parser.add_argument("--lx", type=float, default=1.0, help="Domain length in x.")
    parser.add_argument("--ly", type=float, default=1.0, help="Domain length in y.")
    parser.add_argument("--c", type=float, default=1.0, help="Wave speed.")
    parser.add_argument("--dt", type=float, default=0.002, help="Time step.")

    parser.add_argument(
        "--bc",
        type=str,
        default="dirichlet",
        help=(
            "Boundary condition type (applied on all edges): "
            "dirichlet, neumann, periodic, sponge, mur."
        ),
    )

    parser.add_argument(
        "--ic",
        type=str,
        default="gaussian_pulse",
        help=(
            "Initial condition name: gaussian_pulse, plane_wave, "
            "standing_wave, point, ring, quiet."
        ),
    )

    parser.add_argument(
        "--frames",
        type=int,
        default=500,
        help="Maximum number of frames / time steps to run.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="",
        help="If set, save each frame as an image in this directory.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run headless (no window) and just save frames if output-dir is set.",
    )
    parser.add_argument(
        "--video",
        choices=["", "gif", "mp4"],
        default="",
        help="If set, encode saved frames into a single GIF or MP4 at the end.",
    )
    return parser.parse_args()


def _boundary_type_from_string(name: str) -> BoundaryType:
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


def _setup_wave_simulation(args: argparse.Namespace):
    dx = args.lx / args.nx
    dy = args.ly / args.ny
    bc_type = _boundary_type_from_string(args.bc)

    grid = Grid(
        nx=args.nx,
        ny=args.ny,
        dx=dx,
        dy=dy,
        c=args.c,
        bc_left=bc_type,
        bc_right=bc_type,
        bc_bottom=bc_type,
        bc_top=bc_type,
    )

    ic = get_initial_condition(args.ic, grid)
    state = make_wave_state(grid, ic.u, ic.u_prev, dt=args.dt)

    sponge_mask = None
    if bc_type == BoundaryType.SPONGE:
        sponge_mask = grid.create_sponge_mask()

    output_dir = args.output_dir or None
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    return grid, state, sponge_mask, output_dir


def _setup_shallow_simulation(args: argparse.Namespace):
    dx = args.lx / args.nx
    dy = args.ly / args.ny
    bc_type = _boundary_type_from_string(args.bc)

    grid = Grid(
        nx=args.nx,
        ny=args.ny,
        dx=dx,
        dy=dy,
        c=args.c,
        bc_left=bc_type,
        bc_right=bc_type,
        bc_bottom=bc_type,
        bc_top=bc_type,
    )

    # Use IC displacement as eta, zero velocities.
    ic = get_initial_condition(args.ic, grid)
    eta = ic.u.copy()
    u = grid.create_field()
    v = grid.create_field()
    state = ShallowWaterState(
        grid=grid,
        dt=args.dt,
        g=9.81,
        H=1.0,
        eta=eta,
        u=u,
        v=v,
    )

    sponge_mask = None
    if bc_type == BoundaryType.SPONGE:
        sponge_mask = grid.create_sponge_mask()

    output_dir = args.output_dir or None
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    return grid, state, sponge_mask, output_dir


def _setup_acoustic_simulation(args: argparse.Namespace):
    dx = args.lx / args.nx
    dy = args.ly / args.ny
    bc_type = _boundary_type_from_string(args.bc)

    grid = Grid(
        nx=args.nx,
        ny=args.ny,
        dx=dx,
        dy=dy,
        c=args.c,
        bc_left=bc_type,
        bc_right=bc_type,
        bc_bottom=bc_type,
        bc_top=bc_type,
    )

    ic = get_initial_condition(args.ic, grid)
    p = ic.u.copy()
    vx = grid.create_field()
    vy = grid.create_field()
    state = AcousticState(
        grid=grid,
        dt=args.dt,
        c=args.c,
        rho=1.0,
        p=p,
        vx=vx,
        vy=vy,
    )

    sponge_mask = None
    if bc_type == BoundaryType.SPONGE:
        sponge_mask = grid.create_sponge_mask()

    output_dir = args.output_dir or None
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    return grid, state, sponge_mask, output_dir


def _apply_sponge_if_needed(state, sponge_mask: np.ndarray | None) -> None:
    if sponge_mask is None:
        return
    interior = interior_view(state.u)
    interior *= sponge_mask


def _save_frame_if_needed(output_dir: str | None, frame_index: int, fig: matplotlib.figure.Figure) -> None:
    if not output_dir:
        return
    filename = f"frame_{frame_index:05d}.png"
    path = os.path.join(output_dir, filename)
    fig.savefig(path, dpi=150)


def main() -> None:
    args = _parse_args()

    if args.no_display:
        matplotlib.use("Agg")  # type: ignore[call-arg]

    if args.model == "wave":
        grid, state, sponge_mask, output_dir = _setup_wave_simulation(args)
        get_field = lambda: state.u
    elif args.model == "shallow":
        grid, state, sponge_mask, output_dir = _setup_shallow_simulation(args)
        get_field = lambda: state.eta
    elif args.model == "acoustic":
        grid, state, sponge_mask, output_dir = _setup_acoustic_simulation(args)
        get_field = lambda: state.p
    else:
        raise ValueError(f"Unknown model: {args.model}")

    fig, ax = plt.subplots()
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"2D wave ({args.model})")

    interior = interior_view(get_field())
    im = ax.imshow(
        interior,
        origin="lower",
        extent=[0.0, args.lx, 0.0, args.ly],
        cmap="RdBu_r",
        interpolation="bilinear",
        vmin=-1.0,
        vmax=1.0,
    )
    fig.colorbar(im, ax=ax)

    def onclick(event):
        if event.inaxes != ax:
            return
        # Convert click (x,y) to nearest cell index.
        x, y = event.xdata, event.ydata
        j = int(x / args.lx * grid.nx)
        i = int(y / args.ly * grid.ny)
        i = max(0, min(grid.ny - 1, i))
        j = max(0, min(grid.nx - 1, j))
        field = get_field()
        interior_view(field)[i, j] += 0.5

    if not args.no_display:
        cid = fig.canvas.mpl_connect("button_press_event", onclick)
    else:
        cid = None

    def update(frame_idx: int):
        state.step()
        if hasattr(state, "u"):
            _apply_sponge_if_needed(state, sponge_mask)
        interior = interior_view(get_field())
        im.set_data(interior)
        _save_frame_if_needed(output_dir, frame_idx, fig)
        return (im,)

    anim = FuncAnimation(
        fig,
        update,
        frames=args.frames,
        interval=20,
        blit=True,
    )

    if args.no_display:
        # Run the animation without showing the window.
        for k in range(args.frames):
            update(k)
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()

