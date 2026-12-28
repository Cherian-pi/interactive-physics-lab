import numpy as np
import matplotlib.pyplot as plt
import streamlit as st


# ==========================================================
# Particle in a Box Explorer
# File: modules/modern_physics/particle_in_a_box.py
# ==========================================================
# Infinite square well in natural units:
# hbar = 1, m = 1
# Box domain: 0 <= x <= L
# ==========================================================

HBAR = 1.0
MASS = 1.0


def init_pib_state():
    if "pib_time" not in st.session_state:
        st.session_state.pib_time = 0.0
    if "pib_playing" not in st.session_state:
        st.session_state.pib_playing = False


# ----------------------------------------------------------
# Physics helpers
# ----------------------------------------------------------
def eigen_energy(n, length):
    return (n**2 * np.pi**2 * HBAR**2) / (2.0 * MASS * length**2)



def eigenstate(n, x, length):
    psi = np.zeros_like(x, dtype=float)
    inside = (x >= 0) & (x <= length)
    psi[inside] = np.sqrt(2.0 / length) * np.sin(n * np.pi * x[inside] / length)
    return psi



def time_dependent_superposition(x, length, coeffs, states, t):
    psi_total = np.zeros_like(x, dtype=complex)

    for c, n in zip(coeffs, states):
        psi_n = eigenstate(n, x, length)
        En = eigen_energy(n, length)
        phase = np.exp(-1j * En * t / HBAR)
        psi_total += c * psi_n * phase

    norm = np.sqrt(np.trapezoid(np.abs(psi_total) ** 2, x))
    if norm > 0:
        psi_total /= norm

    return psi_total



def expectation_x(x, density):
    return np.trapezoid(x * density, x)



def expectation_x2(x, density):
    return np.trapezoid((x**2) * density, x)


# ----------------------------------------------------------
# Plotting helpers
# ----------------------------------------------------------
def plot_stationary_states(x, length, n_values):
    fig, ax = plt.subplots(figsize=(8.5, 4.8))

    for n in n_values:
        psi = eigenstate(n, x, length)
        ax.plot(x, psi, label=fr"$\psi_{{{n}}}(x)$")

    ax.axvline(0, linestyle=":", linewidth=1.0)
    ax.axvline(length, linestyle=":", linewidth=1.0)
    ax.axhline(0, linewidth=0.8)
    ax.set_xlabel("Position x")
    ax.set_ylabel("Amplitude")
    ax.set_title("Stationary wavefunctions in an infinite square well")
    ax.legend()
    ax.grid(alpha=0.25)
    return fig



def plot_probability_density(x, density, length, x_mean=None):
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(x, density, label=r"$|\psi(x,t)|^2$")
    ax.axvline(0, linestyle=":", linewidth=1.0)
    ax.axvline(length, linestyle=":", linewidth=1.0)

    if x_mean is not None:
        ax.axvline(x_mean, linestyle="--", linewidth=1.2, label=r"$\langle x \rangle$")

    ax.set_xlabel("Position x")
    ax.set_ylabel("Probability density")
    ax.set_title("Probability density inside the box")
    ax.legend()
    ax.grid(alpha=0.25)
    return fig



def plot_energy_ladder(length, max_n=6, selected=None):
    fig, ax = plt.subplots(figsize=(6.5, 4.8))

    for n in range(1, max_n + 1):
        En = eigen_energy(n, length)
        lw = 2.5 if selected and n in selected else 1.2
        ax.hlines(En, 0.8, 1.2, linewidth=lw)
        ax.text(1.23, En, f"n={n}", va="center")

    ax.set_xlim(0.6, 1.5)
    ax.set_xticks([])
    ax.set_ylabel("Energy")
    ax.set_title("Energy ladder")
    ax.grid(alpha=0.25, axis="y")
    return fig



def metric_card(label, value, help_text=None):
    st.metric(label=label, value=value, help=help_text)


# ----------------------------------------------------------
# UI sections
# ----------------------------------------------------------
def stationary_section():
    st.subheader("Stationary states")

    c1, c2 = st.columns([1.0, 1.3])

    with c1:
        length = st.slider("Box length L", min_value=1.0, max_value=10.0, value=5.0, step=0.5, key="pib_length_stationary")
        max_state = st.slider("Highest state to display", min_value=1, max_value=6, value=3, step=1, key="pib_max_state")
        selected_n = st.slider("Inspect energy for n", min_value=1, max_value=10, value=1, step=1, key="pib_selected_n")

        En = eigen_energy(selected_n, length)
        metric_card("Selected energy", f"{En:.4f}")
        metric_card("Nodes", f"{selected_n - 1}")
        metric_card("Wavelength count", f"{selected_n / 2:.1f}")

    x = np.linspace(-0.5, length + 0.5, 1600)
    n_values = list(range(1, max_state + 1))

    with c2:
        fig = plot_stationary_states(x, length, n_values)
        st.pyplot(fig, clear_figure=True, width="stretch")

    fig2 = plot_energy_ladder(length, max_n=6, selected=[selected_n])
    st.pyplot(fig2, clear_figure=True, width="stretch")



def superposition_section():
    st.subheader("Superposition and time evolution")

    left, right = st.columns([1.0, 1.35])

    with left:
        length = st.slider("Box length", min_value=1.0, max_value=10.0, value=5.0, step=0.5, key="pib_length_super")
        n1 = st.slider("State n₁", min_value=1, max_value=6, value=1, step=1, key="pib_n1")
        n2 = st.slider("State n₂", min_value=1, max_value=6, value=2, step=1, key="pib_n2")
        a1 = st.slider("Amplitude a₁", min_value=0.0, max_value=1.0, value=0.7, step=0.05, key="pib_a1")
        a2 = st.slider("Amplitude a₂", min_value=0.0, max_value=1.0, value=0.7, step=0.05, key="pib_a2")
        animate = st.toggle("Animate time evolution", value=False, key="pib_animate")
        manual_t = st.slider("Manual time", min_value=0.0, max_value=20.0, value=0.0, step=0.1, key="pib_manual_t")

        coeffs = np.array([a1, a2], dtype=complex)
        if np.linalg.norm(coeffs) == 0:
            coeffs = np.array([1.0, 0.0], dtype=complex)
        coeffs = coeffs / np.linalg.norm(coeffs)

        if animate:
            st.session_state.pib_time += 0.08
            t = st.session_state.pib_time
        else:
            st.session_state.pib_time = manual_t
            t = manual_t

    x = np.linspace(0, length, 1400)
    psi_t = time_dependent_superposition(x, length, coeffs, [n1, n2], t)
    density = np.abs(psi_t) ** 2
    real_part = np.real(psi_t)
    imag_part = np.imag(psi_t)
    x_mean = expectation_x(x, density)
    spread = np.sqrt(max(expectation_x2(x, density) - x_mean**2, 0.0))

    with right:
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        ax.plot(x, real_part, label="Re[ψ]")
        ax.plot(x, imag_part, label="Im[ψ]")
        ax.plot(x, density, label="|ψ|²")
        ax.axvline(0, linestyle=":", linewidth=1.0)
        ax.axvline(length, linestyle=":", linewidth=1.0)
        ax.axhline(0, linewidth=0.8)
        ax.set_xlabel("Position x")
        ax.set_ylabel("Amplitude / density")
        ax.set_title("Time-dependent superposition")
        ax.legend()
        ax.grid(alpha=0.25)
        st.pyplot(fig, clear_figure=True, width="stretch")

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        metric_card("⟨x⟩", f"{x_mean:.3f}")
    with m2:
        metric_card("Spread", f"{spread:.3f}")
    with m3:
        metric_card("E₁", f"{eigen_energy(n1, length):.3f}")
    with m4:
        metric_card("E₂", f"{eigen_energy(n2, length):.3f}")

    fig2 = plot_probability_density(x, density, length, x_mean=x_mean)
    st.pyplot(fig2, clear_figure=True, width="stretch")

    if animate:
        st.caption("Animation is active. The superposition phase advances on each rerun.")
        st.rerun()



def equations_panel():
    with st.expander("Model equations", expanded=False):
        st.latex(r"\psi_n(x)=\sqrt{\frac{2}{L}}\sin\left(\frac{n\pi x}{L}\right), \quad 0<x<L")
        st.latex(r"E_n=\frac{n^2\pi^2\hbar^2}{2mL^2}")
        st.latex(r"\Psi(x,t)=\sum_n c_n\,\psi_n(x)e^{-iE_nt/\hbar}")
        st.markdown(
            "This module uses an **infinite square well** in natural units with **ħ = 1** and **m = 1**. "
            "The stationary states are exact eigenstates, while the superposition view shows genuine time evolution."
        )


# ----------------------------------------------------------
# Main runner
# ----------------------------------------------------------
def run():
    st.title("Particle in a Box Explorer")
    st.markdown(
        "Explore stationary states, quantised energy levels, and time-dependent superpositions for a particle confined inside an infinite square well."
    )

    init_pib_state()

    stationary_section()
    st.divider()
    superposition_section()
    equations_panel()

    with st.expander("How to read this module", expanded=True):
        st.markdown(
            """
- The **stationary states** are standing waves that fit exactly inside the box.
- Higher quantum number **n** means more nodes and higher energy.
- The **energy ladder** shows that the allowed energies are discrete, not continuous.
- A single eigenstate has time dependence only through an overall phase, so its probability density stays fixed.
- A **superposition** of two states produces non-trivial time evolution, and the probability density changes with time.
- The expectation value **⟨x⟩** helps connect the wave picture to a measurable quantity.
            """
        )
