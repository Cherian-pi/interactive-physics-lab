from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Photoelectric Effect")
    st.markdown("Shine light on a metal and find out what frees its electrons.")

    show_canvas(Path(__file__).with_name("photoelectric.js"))

    with st.expander("Show equations"):
        st.latex(r"E_{\text{photon}}=hf=\frac{hc}{\lambda}")
        st.latex(r"E_{k,\max}=hf-\phi")
        st.latex(r"eV_{\text{stop}}=E_{k,\max}")
        st.markdown("Work functions are typical values and depend on how clean the surface is. Electron energies are spread evenly from zero to the maximum to keep the graph simple.")
