from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Coupled Pendulums")
    st.markdown("Join pendulums with springs and watch the swing pass between them.")

    show_canvas(Path(__file__).with_name("coupled_pendulums.js"))

    with st.expander("Show equations"):
        st.latex(r"\omega_k^2=\frac gL+4\kappa\sin^2\frac{\pi k}{2N}\qquad k=0,1,\dots,N-1")
        st.latex(r"T_{\text{hand over}}=\frac{\pi}{\omega_1-\omega_0}\quad(N=2)")
        st.markdown("κ is the spring constant divided by the mass of a bob. The full swing is solved, not just small angles, so big swings drift slightly from the formulas. There is no friction.")
