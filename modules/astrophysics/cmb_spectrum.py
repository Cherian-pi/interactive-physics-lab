from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("CMB Power Spectrum")
    st.markdown("Build a universe and compare its first light with what Planck measured.")

    show_canvas(Path(__file__).with_name("cmb_spectrum.js"))

    with st.expander("Show equations"):
        st.latex(r"D_\ell=\frac{\ell(\ell+1)}{2\pi}C_\ell")
        st.latex(r"\theta_{\text{spot}}\approx\frac{180^\circ}{\ell}")
        st.latex(r"\Omega_b+\Omega_c+\Omega_\Lambda+\Omega_k\approx1")
        st.markdown("The curves come from a grid of spectra computed with CAMB, then shifted and tilted for the expansion rate, curvature and n_s. In tests against full CAMB runs they agreed to within about 3% beyond ℓ = 100, and less well on the largest scales when space is curved. The optical depth is fixed at 0.054. Points are the Planck 2018 plik-lite temperature measurements, grouped together. The χ² leaves out the links between neighbouring points and the measurements below ℓ = 30.")
