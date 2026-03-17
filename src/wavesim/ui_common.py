"""Shared UI logic for wavesim (Gradio and desktop app)."""

from __future__ import annotations

IC_OPTIONS = [
    "gaussian_pulse",
    "plane_wave",
    "perpendicular_plane_waves",
    "standing_wave",
    "point",
    "ring",
    "quiet",
]

BC_OPTIONS = ["dirichlet", "neumann", "periodic", "sponge", "mur"]

MODEL_OPTIONS = ["wave", "shallow", "acoustic"]


def build_ic_kwargs(
    ic_name: str,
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
) -> dict:
    """Build ic_kwargs from UI inputs based on selected initial condition."""
    if ic_name == "quiet":
        return {}
    if ic_name == "gaussian_pulse":
        return {"amplitude": amp_g, "x0": x0_g, "y0": y0_g, "sigma": sigma}
    if ic_name == "plane_wave":
        return {"amplitude": amp_pw, "kx": kx, "ky": ky, "phase": phase}
    if ic_name == "perpendicular_plane_waves":
        return {
            "amplitude_x": amp_x,
            "amplitude_y": amp_y,
            "kx": kx_pp,
            "ky": ky_pp,
            "phase_x": phase_x,
            "phase_y": phase_y,
        }
    if ic_name == "standing_wave":
        return {"amplitude": amp_sw, "nx_mode": nx_mode, "ny_mode": ny_mode}
    if ic_name == "point":
        return {"amplitude": amp_pt, "x0": x0_pt, "y0": y0_pt, "radius": None}
    if ic_name == "ring":
        return {
            "amplitude": amp_r,
            "x0": x0_r,
            "y0": y0_r,
            "radius": radius if radius is not None else 0.25,
            "thickness": thickness,
        }
    return {}
