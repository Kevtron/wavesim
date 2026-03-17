# wavesim

2D wave simulation package with support for multiple physical models (classic wave equation, shallow water, acoustic), standard boundary conditions, and simple visualization.

## Installation

From the project root:

```bash
pip install -e .
```

This will install `wavesim` in editable mode along with its dependencies (`numpy`, `matplotlib`).

For the web UI, install with the optional `ui` extras:

```bash
pip install -e ".[ui]"
```

## Web UI

Run the web server and open the interface in your browser:

```bash
wavesim-ui
```

Or:

```bash
python -m wavesim.app
```

The UI lets you select the model, boundary conditions, dimensions (nx, ny, lx, ly), wave speed, time step, initial condition (with adjustable parameters), and run the simulation. Output is shown as a video (MP4 or GIF).

## Usage

After installation you can run simulations via the module entry point:

```bash
python -m wavesim.run --model wave --bc periodic --ic gaussian_pulse
```

- **Model selection**: `--model` can be `wave`, `shallow`, or `acoustic`.
- **Boundary conditions**: `--bc` can be `dirichlet`, `neumann`, `periodic`, `sponge`, or `mur`.
- **Initial conditions**: `--ic` can be `gaussian_pulse`, `plane_wave`, `perpendicular_plane_waves`, `standing_wave`, `point`, `ring`, or `quiet`.

### Example: classic wave equation with Dirichlet walls

Run a vibrating-membrane style problem with fixed boundaries:

```bash
python -m wavesim.run --model wave --bc dirichlet --ic standing_wave --nx 150 --ny 150
```

This uses a standing-wave mode as the initial condition and fixed-value boundaries on all sides.

### Example: shallow-water waves

Simulate a simple shallow-water system with free-surface height and depth-averaged velocities:

```bash
python -m wavesim.run --model shallow --bc periodic --ic gaussian_pulse --nx 128 --ny 128
```

Here the Gaussian pulse initializes the surface height field and the velocities start at zero.

### Example: acoustic pulse

Run a small acoustic pulse in a box with nearly non-reflecting boundaries:

```bash
python -m wavesim.run --model acoustic --bc sponge --ic gaussian_pulse --nx 128 --ny 128
```

The sponge boundary condition damps waves near the edges to approximate an open domain.

### Example: interactive run with mouse clicks

Start a wave simulation and inject disturbances by clicking in the window:

```bash
python -m wavesim.run --model wave --bc neumann --ic quiet --nx 200 --ny 200
```

This starts from a quiet state; each click adds a local bump to the field at the clicked location.

### Example: headless frame dump

To save frames instead of (or in addition to) showing an animation:

```bash
python -m wavesim.run --model wave --bc periodic --ic gaussian_pulse --output-dir out --frames 200 --no-display
```

This command runs a headless simulation (no window), saving PNG frames into `out/`. You can then post-process the frames into a video (e.g. with `ffmpeg`) or analyze them as image data.

See `src/wavesim/run.py` for all available options.

