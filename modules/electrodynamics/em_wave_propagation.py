import time
from dataclasses import dataclass
from typing import Dict

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np
import streamlit as st


# ============================================================
# DRAMATIC 3D PLANE ELECTROMAGNETIC WAVE MODULE
# Lorentz-style structure:
# - Intro cards
# - Left control panel
# - Right cinematic simulation canvas
# - Lower analysis tabs
# - Filled field ribbons instead of thin lines
# - Optional camera orbit and animated Poynting pulse markers
# ============================================================

EPS0 = 8.854187817e-12
MU0 = 4 * np.pi * 1e-7
C0 = 1 / np.sqrt(EPS0 * MU0)

MATERIALS: Dict[str, Dict[str, float]] = {
    "Vacuum": {"eps_r": 1.0, "mu_r": 1.0},
    "Air": {"eps_r": 1.0006, "mu_r": 1.0},
    "Glass-like medium": {"eps_r": 4.0, "mu_r": 1.0},
    "Water-like medium": {"eps_r": 1.77, "mu_r": 1.0},
    "Plastic-like medium": {"eps_r": 2.25, "mu_r": 1.0},
}


@dataclass
class Medium:
    name: str
    eps_r: float
    mu_r: float

    @property
    def eps(self) -> float:
        return self.eps_r * EPS0

    @property
    def mu(self) -> float:
        return self.mu_r * MU0

    @property
    def velocity(self) -> float:
        return 1 / np.sqrt(self.eps * self.mu)

    @property
    def refractive_index(self) -> float:
        return C0 / self.velocity

    @property
    def impedance(self) -> float:
        return np.sqrt(self.mu / self.eps)


# ============================================================
# State helpers
# ============================================================
def init_state():
    defaults = {
        "em3d_playing": False,
        "em3d_time": 0.0,
        "em3d_last_update": time.time(),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value



def update_time(animation_speed: float):
    now = time.time()
    if st.session_state.em3d_playing:
        dt = now - st.session_state.em3d_last_update
        st.session_state.em3d_time += dt * animation_speed
    st.session_state.em3d_last_update = now



def play_pause_reset_controls():
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("▶ Play", width="stretch", key="em3d_play"):
            st.session_state.em3d_playing = True
            st.session_state.em3d_last_update = time.time()
    with c2:
        if st.button("⏸ Pause", width="stretch", key="em3d_pause"):
            st.session_state.em3d_playing = False
    with c3:
        if st.button("↺ Reset", width="stretch", key="em3d_reset"):
            st.session_state.em3d_playing = False
            st.session_state.em3d_time = 0.0
            st.session_state.em3d_last_update = time.time()


# ============================================================
# UI helpers
# ============================================================
def metric_cards(items):
    cols = st.columns(len(items))
    for col, (label, value) in zip(cols, items):
        col.markdown(
            f"""
            <div style="
                padding:0.85rem;
                border:1px solid rgba(120,120,120,0.25);
                border-radius:14px;
                background:linear-gradient(135deg, rgba(255,255,255,0.04), rgba(255,255,255,0.01));
                min-height:74px;
            ">
                <div style="font-size:0.80rem;opacity:0.70;">{label}</div>
                <div style="font-size:1.02rem;font-weight:650;margin-top:0.25rem;">{value}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )



def intro_cards():
    st.title("3D Plane Electromagnetic Wave")
    st.markdown(
        "A cinematic but disciplined simulation of a sinusoidal plane electromagnetic wave. "
        "The goal is to make the geometry of **E**, **B**, **k**, and **S** visually memorable without hiding the physics."
    )

    c1, c2, c3 = st.columns(3)
    cards = [
        (c1, "Geometry", "E ⟂ B ⟂ k", "Electric field along y, magnetic field along z, propagation along x."),
        (c2, "Visual style", "Filled field ribbons", "Coloured translucent planes make the wave easier to read than thin curves."),
        (c3, "Energy", "Animated S flow", "Poynting arrows and pulse markers show energy moving with the wave."),
    ]
    for col, heading, title, body in cards:
        with col:
            st.markdown(
                f"""
                <div style="
                    padding:1rem;
                    border:1px solid rgba(120,120,120,0.25);
                    border-radius:16px;
                    background:linear-gradient(135deg, rgba(255,255,255,0.055), rgba(255,255,255,0.015));
                    min-height:128px;
                ">
                    <div style="font-size:0.82rem;opacity:0.72;">{heading}</div>
                    <div style="font-size:1.12rem;font-weight:700;margin-top:0.2rem;">{title}</div>
                    <div style="font-size:0.92rem;margin-top:0.5rem;line-height:1.35;">{body}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ============================================================
# Physics model
# ============================================================
def make_medium(name: str, eps_r_custom: float | None = None, mu_r_custom: float | None = None) -> Medium:
    base = MATERIALS[name]
    eps_r = base["eps_r"] if eps_r_custom is None else eps_r_custom
    mu_r = base["mu_r"] if mu_r_custom is None else mu_r_custom
    return Medium(name=name, eps_r=eps_r, mu_r=mu_r)



def visual_plane_wave(
    x: np.ndarray,
    t: float,
    e0: float,
    visual_cycles: float,
    animation_rate: float,
    medium: Medium,
):
    x_min = float(np.min(x))
    x_max = float(np.max(x))
    length = x_max - x_min

    visual_wavelength = length / visual_cycles
    k_visual = 2 * np.pi / visual_wavelength
    omega_visual = 2 * np.pi * animation_rate
    phase = k_visual * (x - x_min) - omega_visual * t

    e_y = e0 * np.sin(phase)
    b_z_physical = e_y / medium.velocity
    s_x = e_y**2 / medium.impedance

    return e_y, b_z_physical, s_x, visual_wavelength, k_visual, omega_visual, phase



def physical_reference_values(frequency_hz: float, medium: Medium):
    physical_wavelength = medium.velocity / frequency_hz
    physical_k = 2 * np.pi / physical_wavelength
    physical_omega = 2 * np.pi * frequency_hz
    return physical_wavelength, physical_k, physical_omega


# ============================================================
# Plot functions
# ============================================================
def _set_3d_dark_canvas(ax, dramatic_mode: bool):
    if dramatic_mode:
        ax.set_facecolor("#070A12")
        for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
            axis.pane.set_facecolor((0.02, 0.025, 0.05, 0.95))
            axis.pane.set_edgecolor((0.4, 0.4, 0.55, 0.18))
        ax.grid(True, alpha=0.18)
    else:
        ax.grid(True, alpha=0.22)



def plot_3d_filled_em_wave(
    x: np.ndarray,
    e_y: np.ndarray,
    b_z_physical: np.ndarray,
    s_x: np.ndarray,
    t: float,
    show_edges: bool,
    show_field_arrows: bool,
    show_k_arrow: bool,
    show_poynting_arrow: bool,
    show_energy_pulses: bool,
    dramatic_mode: bool,
    orbit_camera: bool,
    camera_elev: float,
    camera_azim: float,
):
    fig = plt.figure(figsize=(11.5, 6.9))
    if dramatic_mode:
        fig.patch.set_facecolor("#070A12")
    ax = fig.add_subplot(111, projection="3d")
    _set_3d_dark_canvas(ax, dramatic_mode)

    zeros = np.zeros_like(x)
    e_scale = max(np.max(np.abs(e_y)), 1e-12)
    b_scale = max(np.max(np.abs(b_z_physical)), 1e-30)
    b_z_visual = b_z_physical * (e_scale / b_scale)
    s_norm = s_x / max(np.max(s_x), 1e-30)

    e_color = "#2D9CDB" if dramatic_mode else "tab:blue"
    b_color = "#F2994A" if dramatic_mode else "tab:orange"
    s_color = "#27AE60" if dramatic_mode else "tab:green"
    axis_color = "#F2F2F2" if dramatic_mode else "black"

    # Filled E and B ribbons
    X_e = np.vstack([x, x])
    Y_e = np.vstack([zeros, e_y])
    Z_e = np.vstack([zeros, zeros])
    X_b = np.vstack([x, x])
    Y_b = np.vstack([zeros, zeros])
    Z_b = np.vstack([zeros, b_z_visual])

    ax.plot_surface(X_e, Y_e, Z_e, alpha=0.42 if dramatic_mode else 0.36, linewidth=0, antialiased=True, color=e_color, shade=False)
    ax.plot_surface(X_b, Y_b, Z_b, alpha=0.40 if dramatic_mode else 0.34, linewidth=0, antialiased=True, color=b_color, shade=False)

    # Glow/echo layers for dramatic mode
    if dramatic_mode:
        for scale, alpha in [(1.08, 0.16), (1.16, 0.09)]:
            ax.plot_surface(X_e, np.vstack([zeros, e_y * scale]), Z_e, alpha=alpha, linewidth=0, color=e_color, shade=False)
            ax.plot_surface(X_b, Y_b, np.vstack([zeros, b_z_visual * scale]), alpha=alpha, linewidth=0, color=b_color, shade=False)

    ax.plot(x, zeros, zeros, linewidth=1.45, color=axis_color, alpha=0.78, label="Propagation axis x")

    if show_edges:
        ax.plot(x, e_y, zeros, linewidth=2.55, color=e_color, label="Electric field E")
        ax.plot(x, zeros, b_z_visual, linewidth=2.35, linestyle="--", color=b_color, label="Magnetic field B")
    else:
        ax.plot([], [], [], color=e_color, linewidth=4, label="Electric field E filled ribbon")
        ax.plot([], [], [], color=b_color, linewidth=4, label="Magnetic field B filled ribbon")

    if show_field_arrows:
        idx = np.linspace(0, len(x) - 1, 20, dtype=int)
        xq = x[idx]
        yq = np.zeros_like(xq)
        zq = np.zeros_like(xq)
        ax.quiver(xq, yq, zq, np.zeros_like(xq), e_y[idx], np.zeros_like(xq), arrow_length_ratio=0.13, linewidth=1.05, color=e_color, normalize=False)
        ax.quiver(xq, yq, zq, np.zeros_like(xq), np.zeros_like(xq), b_z_visual[idx], arrow_length_ratio=0.13, linewidth=1.05, color=b_color, normalize=False)

    amp = max(e_scale, 1e-9)
    x_start = x.min()
    x_len = 0.22 * (x.max() - x.min())

    if show_k_arrow:
        ax.quiver(x_start, -1.30 * amp, -1.30 * amp, x_len, 0, 0, arrow_length_ratio=0.17, linewidth=2.4, color=axis_color)
        ax.text(x_start + x_len * 1.08, -1.30 * amp, -1.30 * amp, "k", fontsize=13, color=axis_color)

    if show_poynting_arrow:
        ax.quiver(x_start, 1.30 * amp, -1.30 * amp, x_len, 0, 0, arrow_length_ratio=0.17, linewidth=2.5, color=s_color)
        ax.text(x_start + x_len * 1.08, 1.30 * amp, -1.30 * amp, "S = E × B", fontsize=11, color=s_color)

    # Animated energy pulse markers: bright dots moving in +x direction
    if show_energy_pulses:
        n_pulses = 8
        span = x.max() - x.min()
        pulse_positions = (x.min() + ((np.linspace(0, 1, n_pulses, endpoint=False) + 0.18 * t) % 1.0) * span)
        pulse_y = np.zeros_like(pulse_positions)
        pulse_z = -1.08 * amp * np.ones_like(pulse_positions)
        pulse_sizes = 60 + 180 * (0.5 + 0.5 * np.sin(2 * np.pi * np.linspace(0, 1, n_pulses, endpoint=False) - 2 * np.pi * 0.18 * t)) ** 2
        ax.scatter(pulse_positions, pulse_y, pulse_z, s=pulse_sizes, color=s_color, alpha=0.82, depthshade=False, label="Energy pulses")

    if orbit_camera:
        camera_azim = camera_azim + 18 * np.sin(0.55 * t)
        camera_elev = camera_elev + 5 * np.sin(0.35 * t)

    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(-1.52 * amp, 1.52 * amp)
    ax.set_zlim(-1.52 * amp, 1.52 * amp)
    ax.set_xlabel("x: propagation direction", color=axis_color if dramatic_mode else None)
    ax.set_ylabel("y: electric field direction", color=axis_color if dramatic_mode else None)
    ax.set_zlabel("z: magnetic field direction", color=axis_color if dramatic_mode else None)
    ax.set_title(r"Cinematic 3D plane EM wave: E $\perp$ B $\perp$ k", color=axis_color if dramatic_mode else None, pad=16)
    ax.view_init(elev=camera_elev, azim=camera_azim)

    if dramatic_mode:
        ax.tick_params(colors=axis_color)

    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig



def plot_phase_snapshot(x, e_y, b_z_physical, dramatic_mode: bool):
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    if dramatic_mode:
        fig.patch.set_facecolor("#070A12")
        ax.set_facecolor("#070A12")
    e_norm = e_y / max(np.max(np.abs(e_y)), 1e-12)
    b_norm = b_z_physical / max(np.max(np.abs(b_z_physical)), 1e-30)
    e_color = "#2D9CDB" if dramatic_mode else "tab:blue"
    b_color = "#F2994A" if dramatic_mode else "tab:orange"
    text_color = "#F2F2F2" if dramatic_mode else "black"

    ax.plot(x, e_norm, linewidth=2.4, color=e_color, label="E field, normalized")
    ax.fill_between(x, 0, e_norm, alpha=0.26, color=e_color)
    ax.plot(x, b_norm, linewidth=2.1, linestyle="--", color=b_color, label="B field, normalized")
    ax.fill_between(x, 0, b_norm, alpha=0.22, color=b_color)
    ax.axhline(0, linewidth=1, color=text_color, alpha=0.55)
    ax.set_xlabel("Position along propagation axis", color=text_color)
    ax.set_ylabel("Normalized amplitude", color=text_color)
    ax.set_title("Sinusoidal E and B fields remain in phase", color=text_color)
    ax.tick_params(colors=text_color)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig



def plot_energy_flow(x, s_x, dramatic_mode: bool):
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    if dramatic_mode:
        fig.patch.set_facecolor("#070A12")
        ax.set_facecolor("#070A12")
    s_norm = s_x / max(np.max(s_x), 1e-30)
    s_color = "#27AE60" if dramatic_mode else "tab:green"
    text_color = "#F2F2F2" if dramatic_mode else "black"

    ax.plot(x, s_norm, linewidth=2.5, color=s_color, label="Poynting magnitude |S|, normalized")
    ax.fill_between(x, 0, s_norm, alpha=0.32, color=s_color)
    ax.set_xlabel("Position along propagation axis", color=text_color)
    ax.set_ylabel("Normalized energy flow", color=text_color)
    ax.set_title("Energy flow carried by the electromagnetic wave", color=text_color)
    ax.tick_params(colors=text_color)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig



def plot_poynting_vector_3d(x: np.ndarray, e_y: np.ndarray, b_z_physical: np.ndarray, s_x: np.ndarray, dramatic_mode: bool):
    fig = plt.figure(figsize=(10.7, 5.8))
    if dramatic_mode:
        fig.patch.set_facecolor("#070A12")
    ax = fig.add_subplot(111, projection="3d")
    _set_3d_dark_canvas(ax, dramatic_mode)

    zeros = np.zeros_like(x)
    e_scale = max(np.max(np.abs(e_y)), 1e-12)
    b_scale = max(np.max(np.abs(b_z_physical)), 1e-30)
    b_visual = b_z_physical * (e_scale / b_scale)
    s_norm = s_x / max(np.max(s_x), 1e-30)

    e_color = "#2D9CDB" if dramatic_mode else "tab:blue"
    b_color = "#F2994A" if dramatic_mode else "tab:orange"
    s_color = "#27AE60" if dramatic_mode else "tab:green"
    axis_color = "#F2F2F2" if dramatic_mode else "black"

    ax.plot_surface(np.vstack([x, x]), np.vstack([zeros, e_y]), np.vstack([zeros, zeros]), alpha=0.27, color=e_color, linewidth=0, shade=False)
    ax.plot_surface(np.vstack([x, x]), np.vstack([zeros, zeros]), np.vstack([zeros, b_visual]), alpha=0.27, color=b_color, linewidth=0, shade=False)
    ax.plot(x, zeros, zeros, linewidth=1.25, color=axis_color, alpha=0.75, label="Propagation axis")
    ax.plot(x, e_y, zeros, linewidth=2.0, color=e_color, label="E field")
    ax.plot(x, zeros, b_visual, linewidth=2.0, linestyle="--", color=b_color, label="B field")

    idx = np.linspace(0, len(x) - 1, 18, dtype=int)
    arrow_length = 0.44 * (x.max() - x.min()) / len(idx)
    ax.quiver(
        x[idx],
        np.zeros_like(idx, dtype=float),
        -1.18 * e_scale * np.ones_like(idx, dtype=float),
        arrow_length * s_norm[idx],
        np.zeros_like(idx, dtype=float),
        np.zeros_like(idx, dtype=float),
        arrow_length_ratio=0.22,
        linewidth=1.2,
        color=s_color,
    )

    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(-1.45 * e_scale, 1.45 * e_scale)
    ax.set_zlim(-1.45 * e_scale, 1.45 * e_scale)
    ax.set_xlabel("x: propagation", color=axis_color if dramatic_mode else None)
    ax.set_ylabel("y: E direction", color=axis_color if dramatic_mode else None)
    ax.set_zlabel("z: B / S visual layer", color=axis_color if dramatic_mode else None)
    ax.set_title("Poynting vectors point along the propagation direction", color=axis_color if dramatic_mode else None)
    ax.view_init(elev=23, azim=-60)
    if dramatic_mode:
        ax.tick_params(colors=axis_color)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


# ============================================================
# Main module
# ============================================================
def run():
    init_state()
    intro_cards()

    st.divider()

    left, right = st.columns([1, 2.25], gap="large")

    with left:
        st.markdown("### Control panel")
        st.caption("Use presentation mode for a more cinematic simulation. Keep it off when explaining step-by-step.")

        presentation_mode = st.toggle("Presentation mode", value=True, key="em3d_presentation_mode")
        dramatic_mode = st.toggle("Dark cinematic canvas", value=True, key="em3d_dramatic_mode")
        orbit_camera = st.toggle("Auto-orbit camera", value=False, key="em3d_orbit_camera")

        medium_name = st.selectbox("Medium", list(MATERIALS.keys()), index=0, key="em3d_medium")
        custom_medium = st.checkbox("Use custom uniform medium", value=False, key="em3d_custom_medium")

        if custom_medium:
            eps_r_custom = st.slider("Relative permittivity εr", 1.0, 10.0, 2.25, 0.05, key="em3d_epsr")
            mu_r_custom = st.slider("Relative permeability μr", 1.0, 5.0, 1.0, 0.05, key="em3d_mur")
            medium = make_medium(medium_name, eps_r_custom=eps_r_custom, mu_r_custom=mu_r_custom)
        else:
            medium = make_medium(medium_name)

        default_cycles = 3.5 if presentation_mode else 3.0
        default_rate = 1.6 if presentation_mode else 1.2
        default_res = 650 if presentation_mode else 450

        e0 = st.slider("Electric field amplitude E₀", 0.5, 20.0, 7.0 if presentation_mode else 6.0, 0.5, key="em3d_e0")
        visual_cycles = st.slider("Visible wave cycles", 1.0, 8.0, default_cycles, 0.25, key="em3d_visual_cycles")
        animation_rate = st.slider("Oscillation rate", 0.2, 5.0, default_rate, 0.1, key="em3d_animation_rate")
        reference_frequency = st.slider("Reference physical frequency (MHz)", 10.0, 1000.0, 300.0, 10.0, key="em3d_ref_freq_mhz")
        length = st.slider("Visual spatial window", 4.0, 20.0, 11.0 if presentation_mode else 10.0, 0.5, key="em3d_length")
        resolution = st.slider("Resolution", 150, 1000, default_res, 25, key="em3d_resolution")
        animation_speed = st.slider("Animation speed", 0.1, 3.0, 1.2 if presentation_mode else 1.0, 0.1, key="em3d_speed")

        st.markdown("### View options")
        camera_elev = st.slider("Camera elevation", 5, 65, 26 if presentation_mode else 24, 1, key="em3d_elev")
        camera_azim = st.slider("Camera azimuth", -130, 30, -62 if presentation_mode else -58, 1, key="em3d_azim")
        show_edges = st.checkbox("Show field edge curves", value=True, key="em3d_show_edges")
        show_field_arrows = st.checkbox("Show E and B arrows", value=True, key="em3d_show_arrows")
        show_k_arrow = st.checkbox("Show propagation vector k", value=True, key="em3d_show_k")
        show_poynting_arrow = st.checkbox("Show large S vector", value=True, key="em3d_show_s")
        show_energy_pulses = st.checkbox("Show moving energy pulses", value=True, key="em3d_energy_pulses")

        play_pause_reset_controls()

    update_time(animation_speed)
    t = st.session_state.em3d_time

    x = np.linspace(0, length, resolution)
    e_y, b_z_physical, s_x, visual_wavelength, k_visual, omega_visual, phase = visual_plane_wave(
        x=x,
        t=t,
        e0=e0,
        visual_cycles=visual_cycles,
        animation_rate=animation_rate,
        medium=medium,
    )

    reference_frequency_hz = reference_frequency * 1e6
    physical_wavelength, physical_k, physical_omega = physical_reference_values(reference_frequency_hz, medium)

    with right:
        st.markdown("### Main simulation")
        metric_cards(
            [
                ("Wave speed", f"{medium.velocity:,.2e} m/s"),
                ("Visible λ", f"{visual_wavelength:.2f} units"),
                ("Physical λ ref.", f"{physical_wavelength:.3f} m"),
                ("Refractive index", f"{medium.refractive_index:.3f}"),
            ]
        )

        st.pyplot(
            plot_3d_filled_em_wave(
                x=x,
                e_y=e_y,
                b_z_physical=b_z_physical,
                s_x=s_x,
                t=t,
                show_edges=show_edges,
                show_field_arrows=show_field_arrows,
                show_k_arrow=show_k_arrow,
                show_poynting_arrow=show_poynting_arrow,
                show_energy_pulses=show_energy_pulses,
                dramatic_mode=dramatic_mode,
                orbit_camera=orbit_camera,
                camera_elev=camera_elev,
                camera_azim=camera_azim,
            ),
            width="stretch",
        )

        st.caption(
            "Blue ribbon: electric field in the x-y plane. Orange ribbon: magnetic field in the x-z plane. "
            "Green arrows/pulses: electromagnetic energy flow along the propagation direction."
        )

    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs([
        "Phase relation",
        "Energy density",
        "Poynting vectors",
        "Equations",
    ])

    with tab1:
        st.markdown("### Sinusoidal phase relation")
        st.pyplot(plot_phase_snapshot(x, e_y, b_z_physical, dramatic_mode), width="stretch")
        st.markdown(
            "For this plane-wave model, **E and B are in phase**. Their peaks, troughs, and zero-crossings occur together. "
            "The difference is geometric: **E oscillates along y**, while **B oscillates along z**."
        )

    with tab2:
        st.markdown("### Energy carried by the wave")
        s_avg = e0**2 / (2 * medium.impedance)
        st.pyplot(plot_energy_flow(x, s_x, dramatic_mode), width="stretch")
        metric_cards(
            [
                ("Wave impedance", f"{medium.impedance:.2f} Ω"),
                ("Average intensity", f"{s_avg:.3e} W/m²"),
                ("Visible k", f"{k_visual:.3f} rad/unit"),
                ("Visible ω", f"{omega_visual:.3f} rad/s"),
            ]
        )
        st.markdown(
            "The energy-flow curve is always positive because it depends on the square of the field amplitude. "
            "Increasing field amplitude increases energy transport strongly."
        )

    with tab3:
        st.markdown("### Direction of electromagnetic energy flow")
        st.pyplot(plot_poynting_vector_3d(x, e_y, b_z_physical, s_x, dramatic_mode), width="stretch")
        st.markdown(
            "The Poynting vector is **S = E × B**. With E along y and B along z, the cross product points along +x, "
            "the same direction as the propagation vector **k**."
        )

    with tab4:
        st.markdown("### Plane-wave equations")
        st.latex(r"\mathbf{k} = k\,\hat{\mathbf{x}}")
        st.latex(r"\mathbf{E}(x,t) = E_0 \sin(kx - \omega t)\,\hat{\mathbf{y}}")
        st.latex(r"\mathbf{B}(x,t) = \frac{E_0}{v}\sin(kx - \omega t)\,\hat{\mathbf{z}}")
        st.latex(r"\mathbf{E} \perp \mathbf{B}, \qquad \mathbf{E} \perp \mathbf{k}, \qquad \mathbf{B} \perp \mathbf{k}")
        st.latex(r"\mathbf{S} = \frac{1}{\mu}\mathbf{E}\times\mathbf{B}")
        st.latex(r"v = \frac{1}{\sqrt{\mu\epsilon}}, \qquad \lambda = \frac{v}{f}")
        st.info(
            "This is a 3D visualisation of an ideal sinusoidal plane wave in a source-free, uniform medium. "
            "It is intentionally not a near-field antenna simulation or a full Maxwell-grid solver."
        )

    if st.session_state.em3d_playing:
        time.sleep(0.025 if presentation_mode else 0.035)
        st.rerun()


if __name__ == "__main__":
    run()
