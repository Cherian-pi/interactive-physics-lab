from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Black Hole Light Bending")
    st.markdown("See what a black hole does to the light around it.")

    show_canvas(Path(__file__).with_name("black_hole.js"))

    with st.expander("Show equations"):
        st.latex(r"\frac{d^2u}{d\varphi^2}+u=\frac{3GM}{c^2}u^2\qquad u=\frac1r")
        st.latex(r"b_{\text{crit}}=3\sqrt3\,\frac{GM}{c^2}")
        st.latex(r"I_{\text{seen}}=g^4I_{\text{sent}}")
        st.markdown("The black hole does not spin. Every pixel is a light ray followed through curved space. The disc is thin, runs from 6 to 20 GM/c² and is brighter on the side coming towards you. Its colours and swirls are for show.")
