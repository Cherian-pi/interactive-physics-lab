import time
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from utils.common_ui_framework import (
    module_header,
    simulation_layout,
    section_heading,
    metric_row,
    analysis_expander,
    help_expander,
    equation_expander,
)


# ==========================================================
# LC / RLC Circuit Explorer
# Refactored to use the common UI framework
# File: modules/electrodynamics/rlc_circuits.py
# ==========================================================


def init_rlc_state():
    defaults = {
        "rlc_rt_playing": False,
        "rlc_rt_sim_time": 0.0,
        "rlc_rt_last_update": time.time(),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ----------------------------------------------------------
# Physics helpers
# ----------------------------------------------------------
def simulate_free_rlc(L, R, C, q0, i0, t_max, dt):
    n_steps = int(t_max / dt) + 1
    t = np.linspace(0, t_max, n_steps)

    q = np.zeros(n_steps)
    i = np.zeros(n_steps)
    q[0] = q0
    i[0] = i0

    def deriv(qv, iv):
        dqdt = iv
        didt = -(R / L) * iv - (1.0 / (L * C)) * qv
        return dqdt, didt

    for k in range(n_steps - 1):
        qk, ik = q[k], i[k]
        k1_q, k1_i = deriv(qk, ik)
        k2_q, k2_i = deriv(qk + 0.5 * dt * k1_q, ik + 0.5 * dt * k1_i)
        k3_q, k3_i = deriv(qk + 0.5 * dt * k2_q, ik + 0.5 * dt * k2_i)
        k4_q, k4_i = deriv(qk + dt * k3_q, ik + dt * k3_i)
        q[k + 1] = qk + (dt / 6.0) * (k1_q + 2 * k2_q + 2 * k3_q + k4_q)
        i[k + 1] = ik + (dt / 6.0) * (k1_i + 2 * k2_i + 2 * k3_i + k4_i)

    vc = q / C
    vr = R * i
    vl = -(vr + vc)
    ul = 0.5 * L * i**2
    uc = 0.5 * q**2 / C
    utot = ul + uc

    omega0 = 1.0 / np.sqrt(L * C)
    alpha = R / (2.0 * L)

    if np.isclose(R, 0.0):
        regime = "LC oscillation"
    elif alpha < omega0:
        regime = "Underdamped"
    elif np.isclose(alpha, omega0, rtol=1e-3, atol=1e-6):
        regime = "Critically damped"
    else:
        regime = "Overdamped"

    return {
        "t": t,
        "q": q,
        "i": i,
        "vc": vc,
        "vr": vr,
        "vl": vl,
        "ul": ul,
        "uc": uc,
        "utot": utot,
        "omega0": omega0,
        "alpha": alpha,
        "regime": regime,
    }



def simulate_driven_rlc(L, R, C, V0, omega_d, t_max, dt):
    n_steps = int(t_max / dt) + 1
    t = np.linspace(0, t_max, n_steps)

    q = np.zeros(n_steps)
    i = np.zeros(n_steps)

    def deriv(qv, iv, tv):
        drive = V0 * np.sin(omega_d * tv)
        dqdt = iv
        didt = (drive - R * iv - qv / C) / L
        return dqdt, didt

    for k in range(n_steps - 1):
        qk, ik, tk = q[k], i[k], t[k]
        k1_q, k1_i = deriv(qk, ik, tk)
        k2_q, k2_i = deriv(qk + 0.5 * dt * k1_q, ik + 0.5 * dt * k1_i, tk + 0.5 * dt)
        k3_q, k3_i = deriv(qk + 0.5 * dt * k2_q, ik + 0.5 * dt * k2_i, tk + 0.5 * dt)
        k4_q, k4_i = deriv(qk + dt * k3_q, ik + dt * k3_i, tk + dt)
        q[k + 1] = qk + (dt / 6.0) * (k1_q + 2 * k2_q + 2 * k3_q + k4_q)
        i[k + 1] = ik + (dt / 6.0) * (k1_i + 2 * k2_i + 2 * k3_i + k4_i)

    vc = q / C
    vr = R * i
    vin = V0 * np.sin(omega_d * t)
    vl = vin - vr - vc
    omega0 = 1.0 / np.sqrt(L * C)
    alpha = R / (2.0 * L)

    if np.isclose(R, 0.0):
        regime = "LC oscillation"
    elif alpha < omega0:
        regime = "Underdamped"
    elif np.isclose(alpha, omega0, rtol=1e-3, atol=1e-6):
        regime = "Critically damped"
    else:
        regime = "Overdamped"

    return {
        "t": t,
        "q": q,
        "i": i,
        "vc": vc,
        "vr": vr,
        "vl": vl,
        "vin": vin,
        "omega0": omega0,
        "alpha": alpha,
        "regime": regime,
    }



def resonance_curve(L, R, C, V0, omega_min, omega_max, n_points=220):
    omegas = np.linspace(omega_min, omega_max, n_points)
    denom = np.sqrt(R**2 + (omegas * L - 1.0 / (omegas * C + 1e-15)) ** 2)
    current_amp = V0 / denom
    peak_idx = int(np.argmax(current_amp))
    return omegas, current_amp, omegas[peak_idx], current_amp[peak_idx]


# ----------------------------------------------------------
# Plot helpers
# ----------------------------------------------------------
def plot_circuit_snapshot(q, i, L, R, C, V_drive=None):
    vc = q / C
    vr = R * i
    vl = -(vr + vc) if V_drive is None else (V_drive - vr - vc)

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")

    ax.plot([1, 3], [3, 3], linewidth=2)
    ax.plot([4.2, 6.0], [3, 3], linewidth=2)
    ax.plot([7.4, 9.0], [3, 3], linewidth=2)
    ax.plot([9.8, 11], [3, 3], linewidth=2)
    ax.plot([11, 11], [3, 1.2], linewidth=2)
    ax.plot([11, 1], [1.2, 1.2], linewidth=2)
    ax.plot([1, 1], [1.2, 3], linewidth=2)

    ax.plot([3, 3], [2.2, 3.8], linewidth=3)
    ax.plot([4.2, 4.2], [2.2, 3.8], linewidth=3)
    ax.text(3.6, 4.2, "C", ha="center", fontsize=12)

    zig_x = [6.0, 6.2, 6.4, 6.6, 6.8, 7.0, 7.2, 7.4]
    zig_y = [3.0, 3.35, 2.65, 3.35, 2.65, 3.35, 2.65, 3.0]
    ax.plot(zig_x, zig_y, linewidth=2)
    ax.text(6.7, 4.2, "R", ha="center", fontsize=12)

    theta = np.linspace(0, np.pi, 80)
    coil_centers = [9.15, 9.4, 9.65, 9.9]
    radius = 0.12
    for xc in coil_centers:
        ax.plot(xc + radius * np.cos(theta), 3 + 0.35 * np.sin(theta), linewidth=2)
    ax.text(9.55, 4.2, "L", ha="center", fontsize=12)

    arrow_len = 1.4 * np.tanh(abs(i))
    if i >= 0:
        ax.arrow(5.0, 5.0, max(arrow_len, 0.15), 0, head_width=0.18, head_length=0.22, length_includes_head=True)
        ax.text(5.8, 5.25, "Current", ha="center", fontsize=11)
    else:
        ax.arrow(6.4, 5.0, -max(arrow_len, 0.15), 0, head_width=0.18, head_length=0.22, length_includes_head=True)
        ax.text(5.6, 5.25, "Current", ha="center", fontsize=11)

    charge_strength = np.clip(abs(q) / 3.0, 0, 1)
    if q >= 0:
        ax.text(2.8, 1.85, "+", fontsize=16, ha="center")
        ax.text(4.4, 1.85, "−", fontsize=16, ha="center")
    else:
        ax.text(2.8, 1.85, "−", fontsize=16, ha="center")
        ax.text(4.4, 1.85, "+", fontsize=16, ha="center")

    ax.text(0.8, 5.3, f"q = {q:.3f}", fontsize=10, ha="left")
    ax.text(0.8, 4.9, f"i = {i:.3f}", fontsize=10, ha="left")
    ax.text(0.8, 4.5, f"V_C = {vc:.3f}", fontsize=10, ha="left")
    ax.text(0.8, 4.1, f"V_R = {vr:.3f}", fontsize=10, ha="left")
    ax.text(0.8, 3.7, f"V_L = {vl:.3f}", fontsize=10, ha="left")
    if V_drive is not None:
        ax.text(0.8, 3.3, f"V_in = {V_drive:.3f}", fontsize=10, ha="left")

    ax.set_title("Live circuit snapshot")
    return fig



def plot_phase_space(q, i, idx):
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.plot(q, i, linewidth=1.6)
    ax.scatter([q[idx]], [i[idx]], s=28)
    ax.set_xlabel("Charge q")
    ax.set_ylabel("Current i")
    ax.set_title("Phase space")
    ax.grid(alpha=0.25)
    return fig



def plot_live_signals(t, q, i, idx):
    fig, ax = plt.subplots(figsize=(8.8, 3.8))
    ax.plot(t, q, label="q(t)")
    ax.plot(t, i, label="i(t)")
    ax.axvline(t[idx], linestyle="--", linewidth=1.2, label="Live frame")
    ax.set_xlabel("Time")
    ax.set_ylabel("Signal")
    ax.set_title("Live charge and current")
    ax.legend()
    ax.grid(alpha=0.25)
    return fig



def plot_live_voltages(t, vc, vr, vl, idx, vin=None):
    fig, ax = plt.subplots(figsize=(8.8, 3.8))
    ax.plot(t, vc, label="V_C(t)")
    ax.plot(t, vr, label="V_R(t)")
    ax.plot(t, vl, label="V_L(t)")
    if vin is not None:
        ax.plot(t, vin, label="V_in(t)")
    ax.axvline(t[idx], linestyle="--", linewidth=1.2, label="Live frame")
    ax.set_xlabel("Time")
    ax.set_ylabel("Voltage")
    ax.set_title("Live component voltages")
    ax.legend()
    ax.grid(alpha=0.25)
    return fig



def plot_energy_exchange(t, uc, ul, utot):
    fig, ax = plt.subplots(figsize=(8.8, 4.0))
    ax.plot(t, uc, label="Capacitor energy")
    ax.plot(t, ul, label="Inductor energy")
    ax.plot(t, utot, label="Total energy")
    ax.set_xlabel("Time")
    ax.set_ylabel("Energy")
    ax.set_title("Energy exchange")
    ax.legend()
    ax.grid(alpha=0.25)
    return fig



def plot_resonance(omegas, current_amp, omega0, omega_peak):
    fig, ax = plt.subplots(figsize=(8.8, 4.0))
    ax.plot(omegas, current_amp, label="Current amplitude")
    ax.axvline(omega0, linestyle=":", linewidth=1.2, label="Natural angular frequency")
    ax.axvline(omega_peak, linestyle="--", linewidth=1.2, label="Peak response")
    ax.set_xlabel("Driving angular frequency ω")
    ax.set_ylabel("Steady-state current amplitude")
    ax.set_title("Resonance curve")
    ax.legend()
    ax.grid(alpha=0.25)
    return fig


# ----------------------------------------------------------
# Main live section
# ----------------------------------------------------------
def realtime_circuit_section():
    section_heading("Live circuit simulation")

    now = time.time()
    dt_wall = max(0.0, now - st.session_state.rlc_rt_last_update)
    st.session_state.rlc_rt_last_update = now

    controls, display = simulation_layout()

    with controls:
        mode = st.radio("Simulation mode", ["Free RLC", "Driven RLC"], horizontal=True, key="rlc_mode")

        st.markdown("#### Circuit parameters")
        L = st.slider("Inductance L", 0.1, 10.0, 1.0, 0.1, key="rlc_L")
        C = st.slider("Capacitance C", 0.1, 10.0, 1.0, 0.1, key="rlc_C")
        R = st.slider("Resistance R", 0.0, 10.0, 0.8, 0.1, key="rlc_R")

        st.markdown("#### Playback")
        t_max = st.slider("Replay window", 5.0, 80.0, 24.0, 1.0, key="rlc_tmax")
        speed = st.slider("Playback speed", 0.2, 4.0, 1.0, 0.1, key="rlc_speed")

        b1, b2, b3 = st.columns(3)
        with b1:
            if st.button("▶ Play", key="rlc_play", use_container_width=True):
                st.session_state.rlc_rt_playing = True
                st.session_state.rlc_rt_last_update = time.time()
        with b2:
            if st.button("⏸ Pause", key="rlc_pause", use_container_width=True):
                st.session_state.rlc_rt_playing = False
        with b3:
            if st.button("↺ Reset", key="rlc_reset", use_container_width=True):
                st.session_state.rlc_rt_playing = False
                st.session_state.rlc_rt_sim_time = 0.0
                st.session_state.rlc_rt_last_update = time.time()

        if mode == "Free RLC":
            st.markdown("#### Initial conditions")
            q0 = st.slider("Initial charge q(0)", -5.0, 5.0, 1.0, 0.1, key="rlc_q0")
            i0 = st.slider("Initial current i(0)", -5.0, 5.0, 0.0, 0.1, key="rlc_i0")
            result = simulate_free_rlc(L, R, C, q0, i0, t_max, 0.01)
        else:
            st.markdown("#### Driving source")
            V0 = st.slider("Drive amplitude V₀", 0.1, 10.0, 2.0, 0.1, key="rlc_V0")
            omega_d = st.slider("Driving angular frequency ω", 0.1, 5.0, 1.0, 0.05, key="rlc_omega")
            result = simulate_driven_rlc(L, R, C, V0, omega_d, t_max, 0.01)

        if st.session_state.rlc_rt_playing:
            st.session_state.rlc_rt_sim_time = (st.session_state.rlc_rt_sim_time + dt_wall * speed) % t_max

        scrubber = st.slider(
            "Time scrubber",
            min_value=0.0,
            max_value=t_max,
            value=float(min(st.session_state.rlc_rt_sim_time, t_max)),
            step=max(t_max / 600.0, 0.01),
            key="rlc_scrubber",
            disabled=st.session_state.rlc_rt_playing,
        )
        if not st.session_state.rlc_rt_playing:
            st.session_state.rlc_rt_sim_time = scrubber

        idx = min(int((st.session_state.rlc_rt_sim_time / max(t_max, 1e-9)) * (len(result["t"]) - 1)), len(result["t"]) - 1)
        t_now = result["t"][idx]
        q_now = result["q"][idx]
        i_now = result["i"][idx]
        vc_now = result["vc"][idx]
        vl_now = result["vl"][idx]
        omega0 = result["omega0"]
        alpha = result["alpha"]
        regime = result["regime"]

        metric_row([
        ("Time", f"{t_now:.2f}", None),
        ("Current", f"{i_now:.3f}", None),
        ], columns_per_row=2)

        metric_row([
        ("Charge", f"{q_now:.3f}", None),
        ("State", regime, None),
        ], columns_per_row=2)

        metric_row([
        ("V_C", f"{vc_now:.3f}", None),
        ("V_L", f"{vl_now:.3f}", None),
        ], columns_per_row=2)

        metric_row([
        ("ω₀", f"{omega0:.3f}", None),
        ("α", f"{alpha:.3f}", None),
        ], columns_per_row=2)





        # metric_row([
        #     ("Time", f"{t_now:.2f}", None),
        #     ("Current", f"{i_now:.3f}", None),
        #     ("Charge", f"{q_now:.3f}", None),
        #     ("State", regime, None),
        # ])
        # metric_row([
        #     ("V_C", f"{vc_now:.3f}", None),
        #     ("V_L", f"{vl_now:.3f}", None),
        #     ("ω₀", f"{omega0:.3f}", None),
        #     ("α", f"{alpha:.3f}", None),
        # ])

    with display:
        top_left, top_right = st.columns([1.05, 0.95])
        with top_left:
            vin_now = result["vin"][idx] if mode == "Driven RLC" else None
            st.pyplot(plot_circuit_snapshot(q_now, i_now, L, R, C, V_drive=vin_now), clear_figure=True, width="stretch")
        with top_right:
            st.pyplot(plot_phase_space(result["q"], result["i"], idx), clear_figure=True, width="stretch")

        st.pyplot(plot_live_signals(result["t"], result["q"], result["i"], idx), clear_figure=True, width="stretch")
        st.pyplot(
            plot_live_voltages(result["t"], result["vc"], result["vr"], result["vl"], idx, vin=result.get("vin")),
            clear_figure=True,
            width="stretch",
        )

    help_expander(
        """
- Start with the live simulation. Change **R**, **L**, **C**, and watch the whole circuit picture update together.
- **Underdamped** motion keeps oscillating while shrinking.
- **Critically damped** motion returns fastest without oscillating.
- **Overdamped** motion returns more slowly and without oscillation.
- The **current arrow** and **capacitor polarity** make the direction of flow physically visible.
- The **phase-space curve** shows the same behaviour from a dynamical-systems point of view.
        """,
        title="How to read the live simulation",
        expanded=False,
    )

    if st.session_state.rlc_rt_playing:
        time.sleep(0.03)
        st.rerun()


# ----------------------------------------------------------
# Optional deeper analysis
# ----------------------------------------------------------
def free_analysis_section():
    L = st.session_state.get("rlc_L", 1.0)
    C = st.session_state.get("rlc_C", 1.0)
    R = st.session_state.get("rlc_R", 0.8)
    q0 = st.session_state.get("rlc_q0", 1.0)
    i0 = st.session_state.get("rlc_i0", 0.0)
    t_max = st.session_state.get("rlc_tmax", 24.0)

    result = simulate_free_rlc(L, R, C, q0, i0, t_max, 0.01)
    st.pyplot(plot_energy_exchange(result["t"], result["uc"], result["ul"], result["utot"]), clear_figure=True, width="stretch")



def driven_analysis_section():
    L = st.session_state.get("rlc_L", 1.0)
    C = st.session_state.get("rlc_C", 1.0)
    R = st.session_state.get("rlc_R", 0.8)
    V0 = st.session_state.get("rlc_V0", 2.0)

    omega0 = 1.0 / np.sqrt(L * C)
    omegas, amps, omega_peak, _ = resonance_curve(L, R, C, V0, 0.1, 4.5)
    st.pyplot(plot_resonance(omegas, amps, omega0, omega_peak), clear_figure=True, width="stretch")


# ----------------------------------------------------------
# Runner
# ----------------------------------------------------------
def run():
    init_rlc_state()

    module_header(
        "LC / RLC Circuit Explorer",
        "Explore the circuit as a single live simulation first, then open the deeper analysis only when you need it.",
    )

    realtime_circuit_section()

    with analysis_expander("Deeper analysis: free LC / RLC dynamics", expanded=False):
        free_analysis_section()

    with analysis_expander("Deeper analysis: driven RLC and resonance", expanded=False):
        driven_analysis_section()

    equation_expander(
        [
            r"L\frac{d^2q}{dt^2} + R\frac{dq}{dt} + \frac{q}{C} = 0",
            r"L\frac{d^2q}{dt^2} + R\frac{dq}{dt} + \frac{q}{C} = V_0\sin(\omega t)",
            r"\omega_0 = \frac{1}{\sqrt{LC}}, \qquad \alpha = \frac{R}{2L}",
            r"I(\omega)=\frac{V_0}{\sqrt{R^2 + (\omega L - 1/(\omega C))^2}}",
        ],
        notes=(
            "The free circuit behaves mathematically like a damped harmonic oscillator. "
            "The driven circuit adds forcing and shows resonance when the driving frequency approaches the natural frequency."
        ),
        expanded=False,
    )
