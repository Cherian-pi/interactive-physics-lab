from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Semiconductors")
    st.markdown("Join two kinds of crystal to make a diode, an LED or a solar cell.")

    show_canvas(Path(__file__).with_name("semiconductor.js"))

    with st.expander("Show equations"):
        st.latex(r"J=J_s\left(e^{V/V_T}-1\right)-J_{\text{light}}\qquad V_T=\frac{k_BT}{q}")
        st.latex(r"V_{bi}=V_T\ln\frac{N_AN_D}{n_i^2}")
        st.latex(r"\lambda=\frac{hc}{E_g}")
        st.markdown("An ideal diode with a small resistance in series. Every crystal is given the same properties apart from its energy gap, so compare the trends, not exact values. Real LEDs also need layers that trap the electrons. The width of the empty zone is stretched in the drawing.")
