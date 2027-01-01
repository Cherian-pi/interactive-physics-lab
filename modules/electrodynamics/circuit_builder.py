from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Circuit Builder")
    st.markdown("Join batteries, bulbs, resistors and switches, and watch the current flow.")

    show_canvas(Path(__file__).with_name("circuit_builder.js"))

    with st.expander("Show equations"):
        st.latex(r"V=IR\qquad P=I^2R")
        st.latex(r"\sum I_{\text{in}}=\sum I_{\text{out}}\quad\text{at every join}")
        st.latex(r"R_{\text{series}}=R_1+R_2\qquad\frac1{R_{\text{parallel}}}=\frac1{R_1}+\frac1{R_2}")
        st.markdown("Each bulb is treated as a fixed 10 Ω, although a real filament changes as it heats up. Each battery has 0.1 Ω inside it. The dots move at a speed that is easy to see, not the real drift speed of electrons.")
