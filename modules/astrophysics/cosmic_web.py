from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Growth of Structure")
    st.markdown("Start with tiny ripples and let gravity build the cosmic web.")

    show_canvas(Path(__file__).with_name("cosmic_web.js"))

    with st.expander("Show equations"):
        st.latex(r"\nabla^2\phi=\tfrac32H_0^2\Omega_m\frac{\delta}{a}")
        st.latex(r"D(a)\propto H(a)\int_0^a\frac{da}{(aH)^3}")
        st.latex(r"f=\frac{d\ln D}{d\ln a}")
        st.markdown("This is a real particle-mesh simulation with 25 600 particles, but in two dimensions, so the numbers should not be compared with observations. The ripples follow a cold dark matter spectrum, smoothed on small scales for warm and hot dark matter. The box is 100 Mpc/h wide.")
