from __future__ import annotations

import argparse
import os

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from .grid import interior_view
from .runner import SimConfig, create_simulation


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

    config = SimConfig(
        model=args.model,
        bc=args.bc,
        nx=args.nx,
        ny=args.ny,
        lx=args.lx,
        ly=args.ly,
        c=args.c,
        dt=args.dt,
        ic=args.ic,
    )
    sim = create_simulation(config)
    output_dir = args.output_dir or None
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots()
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"2D wave ({args.model})")

    interior = interior_view(sim.get_display_field())
    im = ax.imshow(
        interior,
        origin="lower",
        extent=[0.0, sim.lx, 0.0, sim.ly],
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
        j = int(x / sim.lx * sim.grid.nx)
        i = int(y / sim.ly * sim.grid.ny)
        i = max(0, min(sim.grid.ny - 1, i))
        j = max(0, min(sim.grid.nx - 1, j))
        field = sim.get_display_field()
        interior_view(field)[i, j] += 0.5

    if not args.no_display:
        fig.canvas.mpl_connect("button_press_event", onclick)

    def update(frame_idx: int):
        sim.step()
        interior = interior_view(sim.get_display_field())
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

