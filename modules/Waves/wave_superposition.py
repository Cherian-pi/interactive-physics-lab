import time
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st


# ============================================================
# Wave Superposition & Standing Waves Module
# ============================================================

MODULE_PREFIX = "ws"


# ============================================================
# State helpers
# ============================================================

def _k(name: str) -> str:
    return f"{MODULE_PREFIX}_{name}"


def init_state():
    defaults = {
        _k("playing"): False,
        _k("sim_time"): 0.0,
        _k("last_update"): time.time(),
        _k("history_t"): [],
        _k("history_y"): [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_simulation():
    st.session_state[_k("sim_time")] = 0.0
    st.session_state[_k("history_t")] = []
    st.session_state[_k("history_y")] = []
    st.session_state[_k("last_update")] = time.time()


def update_simulation_time(time_speed: float):
    now = time.time()
    last = st.session_state[_k("last_update")]
    dt_real = max(0.0, now - last)

    if st.session_state[_k("playing")]:
        st.session_state[_k("sim_time")] += dt_real * time_speed

    st.session_state[_k("last_update")] = now
    return dt_real


# ============================================================
# Physics helpers
# ============================================================

def wave_speed(freq_hz: float, wavelength_m: float) -> float:
    return freq_hz * wavelength_m


def wavenumber(wavelength_m: float) -> float:
    return 2.0 * np.pi / wavelength_m if wavelength_m > 0 else 0.0


def angular_frequency(freq_hz: float) -> float:
    return 2.0 * np.pi * freq_hz


def travelling_wave(x, amplitude, wavelength_m, freq_hz, phase_rad, t, direction=1):
    k = wavenumber(wavelength_m)
    omega = angular_frequency(freq_hz)

    if direction == 1:
        return amplitude * np.sin(k * x - omega * t + phase_rad)
    return amplitude * np.sin(k * x + omega * t + phase_rad)


def standing_wave(x, amplitude, wavelength_m, freq_hz, t):
    k = wavenumber(wavelength_m)
    omega = angular_frequency(freq_hz)
    return 2.0 * amplitude * np.sin(k * x) * np.cos(omega * t)


def beat_envelope(x, a1, a2, lam1, lam2, f1, f2, p1, p2, t):
    y1 = travelling_wave(x, a1, lam1, f1, p1, t, direction=1)
    y2 = travelling_wave(x, a2, lam2, f2, p2, t, direction=1)
    return np.abs(y1 + y2)


def node_positions(wavelength_m: float, x_min: float, x_max: float):
    if wavelength_m <= 0:
        return np.array([])
    spacing = wavelength_m / 2.0
    n_min = int(np.floor(x_min / spacing)) - 1
    n_max = int(np.ceil(x_max / spacing)) + 1
    xs = np.array([n * spacing for n in range(n_min, n_max + 1)])
    return xs[(xs >= x_min) & (xs <= x_max)]


def antinode_positions(wavelength_m: float, x_min: float, x_max: float):
    if wavelength_m <= 0:
        return np.array([])
    spacing = wavelength_m / 2.0
    offset = wavelength_m / 4.0
    n_min = int(np.floor((x_min - offset) / spacing)) - 1
    n_max = int(np.ceil((x_max - offset) / spacing)) + 1
    xs = np.array([offset + n * spacing for n in range(n_min, n_max + 1)])
    return xs[(xs >= x_min) & (xs <= x_max)]


def compute_mode_waves(
    x,
    mode_label,
    a1,
    lam1,
    f1,
    p1,
    a2,
    lam2,
    f2,
    p2,
    t,
):
    if mode_label == "Travelling waves":
        y1 = travelling_wave(x, a1, lam1, f1, p1, t, direction=1)
        y2 = travelling_wave(x, a2, lam2, f2, p2, t, direction=1)
        y = y1 + y2
        return y1, y2, y

    if mode_label == "Beats":
        y1 = travelling_wave(x, a1, lam1, f1, p1, t, direction=1)
        y2 = travelling_wave(x, a2, lam2, f2, p2, t, direction=1)
        y = y1 + y2
        return y1, y2, y

    # Standing wave mode
    amp = 0.5 * (a1 + a2)
    lam = 0.5 * (lam1 + lam2)
    freq = 0.5 * (f1 + f2)

    y1 = travelling_wave(x, amp, lam, freq, 0.0, t, direction=1)
    y2 = travelling_wave(x, amp, lam, freq, 0.0, t, direction=-1)
    y = y1 + y2
    return y1, y2, y


def beat_frequency(f1, f2):
    return abs(f1 - f2)


def dominant_speed(mode_label, f1, lam1, f2, lam2):
    if mode_label == "Standing wave":
        return 0.5 * (wave_speed(f1, lam1) + wave_speed(f2, lam2))
    return 0.5 * (wave_speed(f1, lam1) + wave_speed(f2, lam2))


# ============================================================
# Plot helpers
# ============================================================

def build_main_wave_figure(
    x,
    y1,
    y2,
    y,
    mode_label,
    show_wave1,
    show_wave2,
    show_resultant,
    show_nodes,
    show_envelope,
    wavelength_for_nodes,
):
    fig, ax = plt.subplots(figsize=(10, 4.2))

    if show_wave1:
        ax.plot(x, y1, linewidth=1.8, label="Wave 1")

    if show_wave2:
        ax.plot(x, y2, linewidth=1.8, label="Wave 2")

    if show_resultant:
        ax.plot(x, y, linewidth=2.4, label="Resultant")

    if show_envelope and mode_label == "Beats":
        env = np.abs(y)
        ax.plot(x, env, linestyle="--", linewidth=1.3, label="Envelope (+)")
        ax.plot(x, -env, linestyle="--", linewidth=1.3, label="Envelope (-)")

    if show_nodes and mode_label == "Standing wave":
        x_min, x_max = np.min(x), np.max(x)
        nodes = node_positions(wavelength_for_nodes, x_min, x_max)
        if len(nodes) > 0:
            ax.scatter(nodes, np.zeros_like(nodes), s=28, label="Nodes")

    ax.set_xlabel("Position x (m)")
    ax.set_ylabel("Displacement")
    ax.set_title("Wave Profile")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    return fig


def build_time_trace_figure(history_t, history_y, probe_x):
    fig, ax = plt.subplots(figsize=(10, 3.5))

    if len(history_t) > 1:
        ax.plot(history_t, history_y, linewidth=2.0)
    else:
        ax.plot([], [])

    ax.set_xlabel("Time t (s)")
    ax.set_ylabel(f"Displacement at x = {probe_x:.2f} m")
    ax.set_title("Time Trace at Probe Point")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def build_standing_wave_marker_figure(x, y, wavelength_m):
    fig, ax = plt.subplots(figsize=(10, 2.8))

    ax.plot(x, y, linewidth=2.2, label="Standing wave")
    x_min, x_max = np.min(x), np.max(x)

    nodes = node_positions(wavelength_m, x_min, x_max)
    antinodes = antinode_positions(wavelength_m, x_min, x_max)

    if len(nodes) > 0:
        ax.scatter(nodes, np.zeros_like(nodes), s=30, label="Nodes")
    if len(antinodes) > 0:
        y_anti = np.interp(antinodes, x, y)
        ax.scatter(antinodes, y_anti, s=30, label="Antinodes")

    ax.set_xlabel("Position x (m)")
    ax.set_ylabel("Displacement")
    ax.set_title("Nodes and Antinodes")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    return fig


# ============================================================
# UI helpers
# ============================================================

def compact_formula_box(mode_label):
    st.markdown("#### Governing equations")

    if mode_label == "Travelling waves":
        st.latex(r"y_1(x,t)=A_1\sin(k_1x-\omega_1 t+\phi_1)")
        st.latex(r"y_2(x,t)=A_2\sin(k_2x-\omega_2 t+\phi_2)")
        st.latex(r"y(x,t)=y_1+y_2")

    elif mode_label == "Beats":
        st.latex(r"y_1(x,t)=A_1\sin(k_1x-\omega_1 t+\phi_1)")
        st.latex(r"y_2(x,t)=A_2\sin(k_2x-\omega_2 t+\phi_2)")
        st.latex(r"y(x,t)=y_1+y_2")
        st.latex(r"f_{\mathrm{beat}}=\left|f_1-f_2\right|")

    else:
        st.latex(r"y_1(x,t)=A\sin(kx-\omega t)")
        st.latex(r"y_2(x,t)=A\sin(kx+\omega t)")
        st.latex(r"y(x,t)=2A\sin(kx)\cos(\omega t)")


def interpretation_box(mode_label, f1, f2, lam1, lam2, a1, a2):
    st.markdown("### Physical interpretation")

    notes = []

    if mode_label == "Travelling waves":
        notes.append("The resultant profile is the point-by-point sum of the two travelling waves.")
        notes.append("Changing the phase shifts where constructive and destructive interference occur.")
        notes.append("Different wavelengths change the spatial structure of the pattern.")

    elif mode_label == "Beats":
        fb = beat_frequency(f1, f2)
        notes.append(f"Beat frequency ≈ **{fb:.3f} Hz**.")
        notes.append("Beats are strongest when the two frequencies are close but not equal.")
        notes.append("The wave amplitude rises and falls because the two waves drift in and out of phase.")

    else:
        lam = 0.5 * (lam1 + lam2)
        notes.append("A standing wave forms from two waves of the same frequency travelling in opposite directions.")
        notes.append("Nodes remain at zero displacement for all time.")
        notes.append(f"Node spacing ≈ **{lam / 2:.3f} m**.")
        notes.append("Antinodes are the points of maximum oscillation amplitude.")

    notes.append(f"Wave 1 speed ≈ **{wave_speed(f1, lam1):.3f} m/s**.")
    notes.append(f"Wave 2 speed ≈ **{wave_speed(f2, lam2):.3f} m/s**.")

    for line in notes:
        st.markdown(f"- {line}")


# ============================================================
# Main module
# ============================================================

def run():
    init_state()

    st.title("Wave Superposition & Standing Waves")
    st.caption(
        "Explore travelling waves, beats, and standing waves through real-time superposition."
    )

    left_col, right_col = st.columns([1.05, 2.2], gap="large")

    with left_col:
        st.subheader("Controls")

        mode_label = st.radio(
            "Mode",
            ["Travelling waves", "Beats", "Standing wave"],
            index=0,
            key=_k("mode"),
            horizontal=True,
        )

        st.markdown("#### Domain")
        x_max = st.slider(
            "Half-length of string/domain (m)",
            min_value=2.0,
            max_value=20.0,
            value=8.0,
            step=0.5,
            key=_k("x_max"),
        )

        n_points = st.slider(
            "Spatial resolution",
            min_value=300,
            max_value=3000,
            value=1200,
            step=100,
            key=_k("n_points"),
        )

        st.markdown("#### Wave 1")
        a1 = st.slider(
            "Amplitude A₁",
            min_value=0.1,
            max_value=3.0,
            value=1.0,
            step=0.1,
            key=_k("a1"),
        )
        lam1 = st.slider(
            "Wavelength λ₁ (m)",
            min_value=0.5,
            max_value=10.0,
            value=4.0,
            step=0.1,
            key=_k("lam1"),
        )
        f1 = st.slider(
            "Frequency f₁ (Hz)",
            min_value=0.1,
            max_value=5.0,
            value=1.0,
            step=0.1,
            key=_k("f1"),
        )
        phase1_deg = st.slider(
            "Phase φ₁ (deg)",
            min_value=0,
            max_value=360,
            value=0,
            step=5,
            key=_k("phase1_deg"),
        )

        st.markdown("#### Wave 2")
        a2_default = 1.0 if mode_label != "Standing wave" else a1
        lam2_default = 4.3 if mode_label == "Beats" else 4.0
        f2_default = 1.2 if mode_label == "Beats" else 1.0

        a2 = st.slider(
            "Amplitude A₂",
            min_value=0.1,
            max_value=3.0,
            value=a2_default,
            step=0.1,
            key=_k("a2"),
        )
        lam2 = st.slider(
            "Wavelength λ₂ (m)",
            min_value=0.5,
            max_value=10.0,
            value=lam2_default,
            step=0.1,
            key=_k("lam2"),
        )
        f2 = st.slider(
            "Frequency f₂ (Hz)",
            min_value=0.1,
            max_value=5.0,
            value=f2_default,
            step=0.1,
            key=_k("f2"),
        )
        phase2_deg = st.slider(
            "Phase φ₂ (deg)",
            min_value=0,
            max_value=360,
            value=0,
            step=5,
            key=_k("phase2_deg"),
        )

        st.markdown("#### Probe and simulation")
        probe_x = st.slider(
            "Probe position x₀ (m)",
            min_value=-x_max,
            max_value=x_max,
            value=0.0,
            step=0.1,
            key=_k("probe_x"),
        )

        time_speed = st.slider(
            "Time speed",
            min_value=0.1,
            max_value=5.0,
            value=1.0,
            step=0.1,
            key=_k("time_speed"),
        )

        max_history = st.slider(
            "Maximum trace points",
            min_value=100,
            max_value=3000,
            value=800,
            step=100,
            key=_k("max_history"),
        )

        st.markdown("#### Display options")
        show_wave1 = st.checkbox("Show wave 1", value=True, key=_k("show_wave1"))
        show_wave2 = st.checkbox("Show wave 2", value=True, key=_k("show_wave2"))
        show_resultant = st.checkbox("Show resultant", value=True, key=_k("show_resultant"))
        show_nodes = st.checkbox("Show nodes", value=True, key=_k("show_nodes"))
        show_envelope = st.checkbox("Show envelope", value=True, key=_k("show_envelope"))
        show_theory = st.checkbox("Show theory panel", value=True, key=_k("show_theory"))

        st.markdown("#### Simulation")
        b1, b2, b3 = st.columns(3)
        with b1:
            if st.button("Play", use_container_width=True, key=_k("play_btn")):
                st.session_state[_k("playing")] = True
                st.session_state[_k("last_update")] = time.time()
        with b2:
            if st.button("Pause", use_container_width=True, key=_k("pause_btn")):
                st.session_state[_k("playing")] = False
        with b3:
            if st.button("Reset", use_container_width=True, key=_k("reset_btn")):
                st.session_state[_k("playing")] = False
                reset_simulation()

        compact_formula_box(mode_label)

    dt_real = update_simulation_time(time_speed)
    t = st.session_state[_k("sim_time")]

    x = np.linspace(-x_max, x_max, n_points)

    phase1 = np.deg2rad(phase1_deg)
    phase2 = np.deg2rad(phase2_deg)

    y1, y2, y = compute_mode_waves(
        x=x,
        mode_label=mode_label,
        a1=a1,
        lam1=lam1,
        f1=f1,
        p1=phase1,
        a2=a2,
        lam2=lam2,
        f2=f2,
        p2=phase2,
        t=t,
    )

    y_probe = np.interp(probe_x, x, y)

    if st.session_state[_k("playing")]:
        st.session_state[_k("history_t")].append(t)
        st.session_state[_k("history_y")].append(y_probe)

        if len(st.session_state[_k("history_t")]) > max_history:
            st.session_state[_k("history_t")] = st.session_state[_k("history_t")][-max_history:]
            st.session_state[_k("history_y")] = st.session_state[_k("history_y")][-max_history:]

    with right_col:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Time", f"{t:.2f} s")
        with c2:
            st.metric("Probe y(x₀,t)", f"{y_probe:.3f}")
        with c3:
            st.metric("Beat frequency", f"{beat_frequency(f1, f2):.3f} Hz" if mode_label == "Beats" else "—")
        with c4:
            st.metric("Mean wave speed", f"{dominant_speed(mode_label, f1, lam1, f2, lam2):.3f} m/s")

        main_fig = build_main_wave_figure(
            x=x,
            y1=y1,
            y2=y2,
            y=y,
            mode_label=mode_label,
            show_wave1=show_wave1,
            show_wave2=show_wave2,
            show_resultant=show_resultant,
            show_nodes=show_nodes,
            show_envelope=show_envelope,
            wavelength_for_nodes=0.5 * (lam1 + lam2),
        )
        st.pyplot(main_fig, clear_figure=True)

        trace_fig = build_time_trace_figure(
            history_t=st.session_state[_k("history_t")],
            history_y=st.session_state[_k("history_y")],
            probe_x=probe_x,
        )
        st.pyplot(trace_fig, clear_figure=True)

        if mode_label == "Standing wave":
            standing_fig = build_standing_wave_marker_figure(
                x=x,
                y=y,
                wavelength_m=0.5 * (lam1 + lam2),
            )
            st.pyplot(standing_fig, clear_figure=True)

        if show_theory:
            interpretation_box(
                mode_label=mode_label,
                f1=f1,
                f2=f2,
                lam1=lam1,
                lam2=lam2,
                a1=a1,
                a2=a2,
            )

    if st.session_state[_k("playing")]:
        time.sleep(0.05)
        st.rerun()