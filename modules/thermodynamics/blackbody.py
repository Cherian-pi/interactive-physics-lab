from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Blackbody Radiation")
    st.markdown("Change the temperature of a star and watch its colour and light change.")

    show_canvas(Path(__file__).with_name("blackbody.js"))

    with st.expander("Show equations"):
        st.latex(r"B_\lambda(T)=\frac{2hc^2}{\lambda^5}\,\frac{1}{e^{hc/\lambda k_BT}-1}")
        st.latex(r"\lambda_{\text{peak}}=\frac{2.898\ \text{mm K}}{T}")
        st.latex(r"L=4\pi R^2\sigma T^4")
        st.markdown("The colour is worked out from the whole visible spectrum, using an approximation to the eye response measured in 1931, and is shown at full brightness. Real stars also have dark lines in their spectra.")
