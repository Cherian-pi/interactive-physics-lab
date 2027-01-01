from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Gravitational Lensing")
    st.markdown("Bend the light of a distant galaxy around a massive one.")

    show_canvas(Path(__file__).with_name("lensing.js"))

    with st.expander("Show equations"):
        st.latex(r"\beta=\theta-\alpha(\theta)")
        st.latex(r"\theta_E=\sqrt{\frac{4GM}{c^2}\frac{D_{ls}}{D_lD_s}}")
        st.latex(r"\mu=\frac{\text{area of image}}{\text{area of source}}")
        st.markdown("Galaxies and clusters are treated as isothermal, so their bending is the same at every radius, and M is the mass inside the ring. Shear is a simple stretch from nearby matter. The galaxies are drawn, not photographed. Distances assume a flat universe with Ω_m = 0.31.")
