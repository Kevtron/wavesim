"""Gradio UI for wavesim: run simulations from a visual interface."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import gradio as gr

from .runner import SimConfig, run_simulation_to_video
from .ui_common import BC_OPTIONS, IC_OPTIONS, MODEL_OPTIONS, build_ic_kwargs

# Explanations for UI components (each on own line for readability)
MODEL_INFO = (
    "**wave**: Classic 2D wave equation (vibrating membrane).<br>"
    "**shallow**: Linearized shallow-water equations (free-surface height + depth-averaged velocities).<br>"
    "**acoustic**: Acoustic wave model (pressure and velocity fields)."
)
BC_INFO = (
    "**dirichlet**: Fixed at zero at boundaries (like a drum membrane clamped at the edges).<br>"
    "**neumann**: Zero normal derivative (free reflection, waves reflect in-phase).<br>"
    "**periodic**: Wrap-around (domain repeats like a torus).<br>"
    "**sponge**: Damping zone near edges to approximate an open domain.<br>"
    "**mur**: First-order Mur absorbing boundary condition for outgoing waves."
)
IC_INFO = (
    "**gaussian_pulse**: Localized bump with Gaussian shape, zero initial velocity.<br>"
    "**plane_wave**: Sinusoidal pattern sin(kx·x + ky·y + phase).<br>"
    "**perpendicular_plane_waves**: Two plane waves at right angles.<br>"
    "**standing_wave**: Mode sin(π·nx·x/Lx)·sin(π·ny·y/Ly), suited for Dirichlet boundaries.<br>"
    "**point**: Compact bump at a single location.<br>"
    "**ring**: Annular bump at a given radius from center.<br>"
    "**quiet**: Zero initial state (no disturbance)."
)


def run_sim(
    model: str,
    bc: str,
    nx: int,
    ny: int,
    lx: float,
    ly: float,
    c: float,
    dt: float,
    ic: str,
    frames: int,
    video_format: str,
    amp_g: float,
    x0_g: float,
    y0_g: float,
    sigma: float,
    amp_pw: float,
    kx: float,
    ky: float,
    phase: float,
    amp_x: float,
    amp_y: float,
    kx_pp: float,
    ky_pp: float,
    phase_x: float,
    phase_y: float,
    amp_sw: float,
    nx_mode: int,
    ny_mode: int,
    amp_pt: float,
    x0_pt: float,
    y0_pt: float,
    amp_r: float,
    x0_r: float,
    y0_r: float,
    radius: float | None,
    thickness: float | None,
) -> str | None:
    """Run simulation and return path to video file."""
    if nx < 2 or ny < 2:
        raise gr.Error("Grid dimensions must be at least 2")
    if lx <= 0 or ly <= 0:
        raise gr.Error("Domain length must be positive")
    if dt <= 0:
        raise gr.Error("Time step must be positive")
    if frames < 1:
        raise gr.Error("Frames must be at least 1")

    ic_kwargs = build_ic_kwargs(
        ic,
        amp_g,
        x0_g,
        y0_g,
        sigma,
        amp_pw,
        kx,
        ky,
        phase,
        amp_x,
        amp_y,
        kx_pp,
        ky_pp,
        phase_x,
        phase_y,
        amp_sw,
        nx_mode,
        ny_mode,
        amp_pt,
        x0_pt,
        y0_pt,
        amp_r,
        x0_r,
        y0_r,
        radius,
        thickness,
    )

    config = SimConfig(
        model=model,
        bc=bc,
        nx=nx,
        ny=ny,
        lx=lx,
        ly=ly,
        c=c,
        dt=dt,
        ic=ic,
        ic_kwargs=ic_kwargs,
    )

    suffix = ".mp4" if video_format == "mp4" else ".gif"
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)

    try:
        run_simulation_to_video(
            config,
            max_frames=frames,
            output_path=path,
            video_format=video_format,
        )
        return path
    except Exception as e:
        if Path(path).exists():
            Path(path).unlink()
        raise gr.Error(str(e)) from e


IC_TO_TAB_INDEX = {
    "gaussian_pulse": 0,
    "plane_wave": 1,
    "perpendicular_plane_waves": 2,
    "standing_wave": 3,
    "point": 4,
    "ring": 5,
    "quiet": 6,
}


def _select_ic_tab(ic_name: str):
    """Return tab selection update and accordion visibility."""
    idx = IC_TO_TAB_INDEX.get(ic_name, 0)
    return gr.Tabs.update(selected=idx), gr.update(visible=(ic_name != "quiet"))


def create_ui() -> gr.Blocks:
    """Create the Gradio interface."""
    with gr.Blocks(title="Wavesim", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 2D Wave Simulation")

        with gr.Row():
            with gr.Column(scale=1):
                model = gr.Dropdown(
                    choices=MODEL_OPTIONS,
                    value="wave",
                    label="Model",
                    info=MODEL_INFO,
                )
                bc = gr.Dropdown(
                    choices=BC_OPTIONS,
                    value="periodic",
                    label="Boundary conditions",
                    info=BC_INFO,
                )
                ic = gr.Dropdown(
                    choices=IC_OPTIONS,
                    value="gaussian_pulse",
                    label="Initial condition",
                    info=IC_INFO,
                )

                gr.Markdown("### Dimensions")
                with gr.Row():
                    nx = gr.Number(
                        value=128,
                        label="nx",
                        minimum=2,
                        maximum=512,
                        step=1,
                        info="Number of grid points in the x-direction.",
                    )
                    ny = gr.Number(
                        value=128,
                        label="ny",
                        minimum=2,
                        maximum=512,
                        step=1,
                        info="Number of grid points in the y-direction.",
                    )
                with gr.Row():
                    lx = gr.Number(
                        value=1.0,
                        label="lx",
                        minimum=0.01,
                        step=0.1,
                        info="Physical length of the domain in the x-direction.",
                    )
                    ly = gr.Number(
                        value=1.0,
                        label="ly",
                        minimum=0.01,
                        step=0.1,
                        info="Physical length of the domain in the y-direction.",
                    )

                gr.Markdown("### Physics")
                with gr.Row():
                    c = gr.Number(
                        value=1.0,
                        label="Wave speed (c)",
                        minimum=0.01,
                        step=0.1,
                        info="Propagation speed of waves in the medium.",
                    )
                    dt = gr.Number(
                        value=0.002,
                        label="Time step (dt)",
                        minimum=1e-6,
                        step=0.0001,
                        info="Time step for the simulation. Smaller values are more accurate but slower.",
                    )

                gr.Markdown("### Run")
                with gr.Row():
                    frames = gr.Number(
                        value=200,
                        label="Frames",
                        minimum=1,
                        step=1,
                        info="Number of time steps to simulate. More frames = longer video.",
                    )
                    video_format = gr.Radio(
                        choices=["mp4", "gif"],
                        value="mp4",
                        label="Output format",
                        info="MP4 is smaller; GIF loops automatically in browsers.",
                    )

                ic_params_accordion = gr.Accordion("Initial condition parameters", open=True)
                with ic_params_accordion:
                    ic_tabs = gr.Tabs(selected=0)
                    with ic_tabs:
                        with gr.Tab("Gaussian", id=0):
                            gr.Markdown("*Gaussian pulse: localized bump with zero initial velocity*")
                            amplitude = gr.Number(
                                value=1.0,
                                label="Amplitude",
                                step=0.1,
                                info="Peak height of the pulse.",
                            )
                            with gr.Row():
                                x0 = gr.Number(
                                    value=0.5,
                                    label="x0 (center)",
                                    step=0.1,
                                    info="x-coordinate of the pulse center.",
                                )
                                y0 = gr.Number(
                                    value=0.5,
                                    label="y0 (center)",
                                    step=0.1,
                                    info="y-coordinate of the pulse center.",
                                )
                            sigma = gr.Number(
                                value=0.1,
                                label="Sigma",
                                step=0.01,
                                info="Width of the Gaussian (larger = broader pulse).",
                            )
                        with gr.Tab("Plane wave", id=1):
                            gr.Markdown("*Plane wave: sinusoidal pattern sin(kx·x + ky·y + phase)*")
                            amplitude_pw = gr.Number(
                                value=1.0,
                                label="Amplitude",
                                step=0.1,
                                info="Peak amplitude of the wave.",
                            )
                            with gr.Row():
                                kx = gr.Number(
                                    value=6.28,
                                    label="kx",
                                    step=0.1,
                                    info="Wavenumber in x (≈2π gives one wavelength across domain).",
                                )
                                ky = gr.Number(
                                    value=0.0,
                                    label="ky",
                                    step=0.1,
                                    info="Wavenumber in y (0 = wave propagates along x).",
                                )
                            phase = gr.Number(
                                value=0.0,
                                label="Phase",
                                step=0.1,
                                info="Phase offset in radians.",
                            )
                        with gr.Tab("Perpendicular", id=2):
                            gr.Markdown("*Perpendicular plane waves: two waves at right angles*")
                            with gr.Row():
                                amplitude_x = gr.Number(
                                    value=1.0,
                                    label="Amplitude X",
                                    step=0.1,
                                    info="Amplitude of the wave along x.",
                                )
                                amplitude_y = gr.Number(
                                    value=1.0,
                                    label="Amplitude Y",
                                    step=0.1,
                                    info="Amplitude of the wave along y.",
                                )
                            with gr.Row():
                                kx_pp = gr.Number(
                                    value=6.28,
                                    label="kx",
                                    step=0.1,
                                    info="Wavenumber for the x-direction wave.",
                                )
                                ky_pp = gr.Number(
                                    value=6.28,
                                    label="ky",
                                    step=0.1,
                                    info="Wavenumber for the y-direction wave.",
                                )
                            with gr.Row():
                                phase_x = gr.Number(
                                    value=0.0,
                                    label="Phase X",
                                    step=0.1,
                                    info="Phase of the x-direction wave.",
                                )
                                phase_y = gr.Number(
                                    value=0.0,
                                    label="Phase Y",
                                    step=0.1,
                                    info="Phase of the y-direction wave.",
                                )
                        with gr.Tab("Standing", id=3):
                            gr.Markdown("*Standing wave: mode sin(π·nx·x/Lx)·sin(π·ny·y/Ly)*")
                            amplitude_sw = gr.Number(
                                value=1.0,
                                label="Amplitude",
                                step=0.1,
                                info="Peak amplitude of the mode.",
                            )
                            with gr.Row():
                                nx_mode = gr.Number(
                                    value=1,
                                    label="nx mode",
                                    minimum=1,
                                    step=1,
                                    info="Number of half-wavelengths in x (1 = fundamental mode).",
                                )
                                ny_mode = gr.Number(
                                    value=1,
                                    label="ny mode",
                                    minimum=1,
                                    step=1,
                                    info="Number of half-wavelengths in y.",
                                )
                        with gr.Tab("Point", id=4):
                            gr.Markdown("*Point: compact bump at a single location*")
                            amplitude_pt = gr.Number(
                                value=1.0,
                                label="Amplitude",
                                step=0.1,
                                info="Peak height of the bump.",
                            )
                            with gr.Row():
                                x0_pt = gr.Number(
                                    value=0.5,
                                    label="x0 (center)",
                                    step=0.1,
                                    info="x-coordinate of the bump center.",
                                )
                                y0_pt = gr.Number(
                                    value=0.5,
                                    label="y0 (center)",
                                    step=0.1,
                                    info="y-coordinate of the bump center.",
                                )
                        with gr.Tab("Ring", id=5):
                            gr.Markdown("*Ring: annular bump at a given radius from center*")
                            amplitude_r = gr.Number(
                                value=1.0,
                                label="Amplitude",
                                step=0.1,
                                info="Peak height of the ring.",
                            )
                            with gr.Row():
                                x0_r = gr.Number(
                                    value=0.5,
                                    label="x0 (center)",
                                    step=0.1,
                                    info="x-coordinate of the ring center.",
                                )
                                y0_r = gr.Number(
                                    value=0.5,
                                    label="y0 (center)",
                                    step=0.1,
                                    info="y-coordinate of the ring center.",
                                )
                            with gr.Row():
                                radius = gr.Number(
                                    value=0.25,
                                    label="Radius",
                                    step=0.01,
                                    info="Distance from center to the ring peak.",
                                )
                                thickness = gr.Number(
                                    value=0.05,
                                    label="Thickness",
                                    step=0.01,
                                    info="Width of the ring (larger = thicker annulus).",
                                )
                        with gr.Tab("Quiet", id=6):
                            gr.Markdown("*No parameters for quiet initial condition.*")

                ic.change(
                    fn=_select_ic_tab,
                    inputs=ic,
                    outputs=[ic_tabs, ic_params_accordion],
                )
                demo.load(
                    fn=_select_ic_tab,
                    inputs=ic,
                    outputs=[ic_tabs, ic_params_accordion],
                )

                run_btn = gr.Button("Run simulation", variant="primary")

            with gr.Column(scale=2):
                video_out = gr.Video(label="Simulation output")

        run_btn.click(
            fn=run_sim,
            inputs=[
                model,
                bc,
                nx,
                ny,
                lx,
                ly,
                c,
                dt,
                ic,
                frames,
                video_format,
                amplitude,
                x0,
                y0,
                sigma,
                amplitude_pw,
                kx,
                ky,
                phase,
                amplitude_x,
                amplitude_y,
                kx_pp,
                ky_pp,
                phase_x,
                phase_y,
                amplitude_sw,
                nx_mode,
                ny_mode,
                amplitude_pt,
                x0_pt,
                y0_pt,
                amplitude_r,
                x0_r,
                y0_r,
                radius,
                thickness,
            ],
            outputs=video_out,
        )

    return demo


def main() -> None:
    """Launch the Gradio app."""
    demo = create_ui()
    demo.launch()


if __name__ == "__main__":
    main()
