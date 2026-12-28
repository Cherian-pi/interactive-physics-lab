from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("🌌 Expanding Universe")
    st.markdown("Choose what the universe is made of, then play its history from the beginning.")

    show_canvas(Path(__file__).with_name("expanding_universe.js"))

    with st.expander("Show equations"):
        st.latex(r"\frac{H^2}{H_0^2}=\Omega_r a^{-4}+\Omega_m a^{-3}+\Omega_k a^{-2}+\Omega_{DE}\,a^{-3(1+w_0+w_a)}e^{-3w_a(1-a)}")
        st.latex(r"w(a)=w_0+w_a(1-a)")
        st.latex(r"\frac{\ddot a}{a}=-\frac{H_0^2}{2}\sum_i\Omega_i(a)\,(1+3w_i)")
        st.markdown("The radiation density is fixed at 9.2 × 10⁻⁵. The dashed reference curve uses H₀ = 67.4 km/s/Mpc and Ωm = 0.315.")
