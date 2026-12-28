import numpy as np
import matplotlib.pyplot as plt
import streamlit as st


# ==========================================================
# Quantum Tunnelling Explorer
# File: modules/modern_physics/quantum_tunnelling.py
# ==========================================================
# Natural units are used for clarity:
# hbar = 1, m = 1
# This keeps the expressions simple and stable for teaching.
# ==========================================================

HBAR = 1.0
MASS = 1.0


def init_qt_state():
    if "qt_playing" not in st.session_state:
        st.session_state.qt_playing = False
    if "qt_phase" not in st.session_state:
        st.session_state.qt_phase = 0.0
    if "qt_last_t" not in st.session_state:
        st.session_state.qt_last_t = 0.0


# ----------------------------------------------------------
# Physics helpers
# ----------------------------------------------------------
def wave_numbers(energy, barrier_height):
    k = np.sqrt(max(2 * MASS * energy, 1e-12)) / HBAR
    if energy < barrier_height:
        kappa = np.sqrt(max(2 * MASS * (barrier_height - energy), 1e-12)) / HBAR
        return k, kappa, True
    q = np.sqrt(max(2 * MASS * (energy - barrier_height), 1e-12)) / HBAR
    return k, q, False


def tunnelling_transmission(energy, barrier_height, width):
    """
    Transmission coefficient for a finite rectangular barrier.
    Natural units: hbar = m = 1.
    """
    if energy <= 0:
        return 0.0

    if np.isclose(width, 0.0):
        return 1.0

    if energy < barrier_height:
        k, kappa, _ = wave_numbers(energy, barrier_height)
        denom = 1.0 + (barrier_height**2 * np.sinh(kappa * width) ** 2) / (
            4.0 * energy * (barrier_height - energy)
        )
        return float(1.0 / denom)

    if np.isclose(energy, barrier_height):
        denom = 1.0 + barrier_height * width**2 / 2.0
        return float(1.0 / denom)

    k, q, _ = wave_numbers(energy, barrier_height)
    denom = 1.0 + (barrier_height**2 * np.sin(q * width) ** 2) / (
        4.0 * energy * (energy - barrier_height)
    )
    return float(1.0 / denom)


def reflection_from_transmission(transmission):
    return float(max(0.0, 1.0 - transmission))


def classical_transmission(energy, barrier_height):
    return 1.0 if energy >= barrier_height else 0.0


def build_piecewise_wave(energy, barrier_height, width, x, phase=0.0):
    """
    Construct a teaching-oriented piecewise wave profile.
    This is not a full boundary-matched exact solution.
    It is designed to clearly show:
    - incident + reflected region
    - decaying barrier region when E < V0
    - transmitted region
    while keeping the UI responsive and visually intuitive.
    """
    transmission = tunnelling_transmission(energy, barrier_height, width)
    reflection = reflection_from_transmission(transmission)

    amp_inc = 1.0
    amp_ref = np.sqrt(reflection)
    amp_trans = np.sqrt(transmission)

    left = x < 0
    middle = (x >= 0) & (x <= width)
    right = x > width

    psi = np.zeros_like(x, dtype=float)

    if energy < barrier_height:
        k, kappa, _ = wave_numbers(energy, barrier_height)

        psi[left] = (
            amp_inc * np.cos(k * x[left] - phase)
            + amp_ref * np.cos(k * x[left] + phase)
        )

        if np.any(middle):
            decay = np.exp(-kappa * x[middle])
            decay_norm = np.exp(-kappa * width) if width > 0 else 1.0
            psi[middle] = (amp_inc + amp_ref) * decay / max(decay_norm, 1e-8) * amp_trans

        psi[right] = amp_trans * np.cos(k * (x[right] - width) - phase)

    else:
        k, q, _ = wave_numbers(energy, barrier_height)

        psi[left] = (
            amp_inc * np.cos(k * x[left] - phase)
            + amp_ref * np.cos(k * x[left] + phase)
        )

        if np.any(middle):
            psi[middle] = (amp_inc + amp_ref) * np.cos(q * x[middle] - phase)

        psi[right] = amp_trans * np.cos(k * (x[right] - width) - phase)

    prob_density = psi**2
    potential = np.where((x >= 0) & (x <= width), barrier_height, 0.0)

    return psi, prob_density, potential, transmission, reflection


def decoherence_visibility(base_density, x, width, coherence):
    """
    A simple phenomenological visibility reduction.
    coherence = 1   -> fully coherent interference
    coherence = 0   -> smoothed / washed-out pattern
    """
    smooth = np.convolve(base_density, np.ones(41) / 41.0, mode="same")
    return coherence * base_density + (1.0 - coherence) * smooth


# ----------------------------------------------------------
# Plotting helpers
# ----------------------------------------------------------
def metric_card(label, value, help_text=None):
    st.metric(label=label, value=value, help=help_text)


def plot_wavefunction(x, psi, potential, energy, width):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(x, psi, label="Wavefunction ψ(x)")
    ax.plot(x, potential / max(np.max(potential), 1e-8), linestyle="--", label="Barrier shape (scaled)")
    ax.axhline(0, linewidth=0.8)
    ax.axvline(0, linestyle=":", linewidth=1.0)
    ax.axvline(width, linestyle=":", linewidth=1.0)
    ax.set_xlabel("Position x")
    ax.set_ylabel("Amplitude")
    ax.set_title("Wavefunction across a finite potential barrier")
    ax.legend()
    ax.grid(alpha=0.25)
    return fig



def plot_probability_density(x, density, potential, energy, barrier_height, width):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(x, density, label="|ψ(x)|²")

    if barrier_height > 0:
        scaled_energy = np.full_like(x, energy / barrier_height)
        scaled_barrier = potential / barrier_height
        ax.plot(x, scaled_barrier, linestyle="--", label="V(x) / V₀")
        ax.plot(x, scaled_energy, linestyle=":", label="E / V₀")

    ax.axvline(0, linestyle=":", linewidth=1.0)
    ax.axvline(width, linestyle=":", linewidth=1.0)
    ax.set_xlabel("Position x")
    ax.set_ylabel("Relative scale")
    ax.set_title("Probability density and barrier profile")
    ax.legend()
    ax.grid(alpha=0.25)
    return fig



def plot_transmission_comparison(quantum_t, classical_t):
    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    labels = ["Classical", "Quantum"]
    values = [classical_t, quantum_t]
    ax.bar(labels, values)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Transmission probability")
    ax.set_title("Classical vs quantum transmission")
    ax.grid(axis="y", alpha=0.25)
    return fig


# ----------------------------------------------------------
# UI sections
# ----------------------------------------------------------
def controls_section():
    st.subheader("Controls")

    col1, col2 = st.columns(2)

    with col1:
        energy = st.slider("Particle energy E", min_value=0.05, max_value=8.0, value=2.0, step=0.05)
        barrier_height = st.slider("Barrier height V₀", min_value=0.2, max_value=10.0, value=4.0, step=0.1)
        width = st.slider("Barrier width a", min_value=0.2, max_value=6.0, value=2.0, step=0.05)

    with col2:
        coherence = st.slider("Coherence / which-path visibility", min_value=0.0, max_value=1.0, value=1.0, step=0.05)
        animate = st.toggle("Animate phase", value=False)
        x_extent = st.slider("Spatial extent", min_value=6.0, max_value=20.0, value=10.0, step=1.0)

    return energy, barrier_height, width, coherence, animate, x_extent



def interpretation_box(energy, barrier_height, transmission, reflection):
    if energy < barrier_height:
        st.info(
            f"Here E < V₀, so a classical particle would be fully blocked. "
            f"Quantum mechanically the wavefunction penetrates the barrier and gives a non-zero transmission T ≈ {transmission:.4f}."
        )
    else:
        st.info(
            f"Here E ≥ V₀, so transmission is classically allowed. "
            f"Quantum mechanics still matters because partial reflection can remain, giving T ≈ {transmission:.4f} and R ≈ {reflection:.4f}."
        )



def equations_panel():
    with st.expander("Model equations", expanded=False):
        st.latex(r"T(E<V_0)=\left[1+\frac{V_0^2\sinh^2(\kappa a)}{4E(V_0-E)}\right]^{-1}")
        st.latex(r"\kappa=\frac{\sqrt{2m(V_0-E)}}{\hbar}")
        st.latex(r"T(E>V_0)=\left[1+\frac{V_0^2\sin^2(qa)}{4E(E-V_0)}\right]^{-1}")
        st.latex(r"q=\frac{\sqrt{2m(E-V_0)}}{\hbar}")
        st.markdown(
            "This module uses natural units with **ħ = 1** and **m = 1** so the structure of the tunnelling physics is easier to explore interactively."
        )


# ----------------------------------------------------------
# Main runner
# ----------------------------------------------------------
def run():
    st.title("Quantum Tunnelling Explorer")
    st.markdown(
        "Explore how a quantum particle can cross a potential barrier even when its energy is lower than the barrier height."
    )

    init_qt_state()

    energy, barrier_height, width, coherence, animate, x_extent = controls_section()

    if animate:
        st.session_state.qt_phase += 0.18
    else:
        st.session_state.qt_phase = 0.0

    x = np.linspace(-x_extent, x_extent, 1600)
    psi, density, potential, transmission, reflection = build_piecewise_wave(
        energy=energy,
        barrier_height=barrier_height,
        width=width,
        x=x,
        phase=st.session_state.qt_phase,
    )

    visible_density = decoherence_visibility(density, x, width, coherence)
    classical_t = classical_transmission(energy, barrier_height)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        metric_card("Quantum T", f"{transmission:.4f}", "Transmission probability")
    with m2:
        metric_card("Quantum R", f"{reflection:.4f}", "Reflection probability")
    with m3:
        metric_card("Classical T", f"{classical_t:.1f}")
    with m4:
        regime = "Tunnelling" if energy < barrier_height else "Above barrier"
        metric_card("Regime", regime)

    interpretation_box(energy, barrier_height, transmission, reflection)

    c1, c2 = st.columns([1.5, 1.0])

    with c1:
        fig1 = plot_wavefunction(x, psi, potential, energy, width)
        st.pyplot(fig1, clear_figure=True, width="stretch")

    with c2:
        fig3 = plot_transmission_comparison(transmission, classical_t)
        st.pyplot(fig3, clear_figure=True, width="stretch")

    fig2 = plot_probability_density(x, visible_density, potential, energy, barrier_height, width)
    st.pyplot(fig2, clear_figure=True, width="stretch")

    equations_panel()

    with st.expander("How to read this simulation", expanded=True):
        st.markdown(
            """
- **Wavefunction plot** shows the oscillatory incoming and reflected wave on the left, the barrier region in the middle, and the transmitted wave on the right.
- When **E < V₀**, the amplitude inside the barrier decays, which is the visual signature of tunnelling.
- **Probability density** shows where the particle is more likely to be detected.
- The **coherence slider** acts as a teaching model for reduced interference visibility. Lower coherence washes out fine structure.
- The **Classical vs Quantum** comparison highlights the essential difference: classical transmission is zero below the barrier, but quantum transmission is not.
            """
        )

    if animate:
        st.caption("Animation is active. The phase is being advanced on each rerun.")
        st.rerun()
