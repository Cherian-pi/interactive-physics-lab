from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("🌊 Wave Interference")
    st.markdown("Drag the sources and the probe around the ripple tank to find where waves add and where they cancel.")

    show_canvas(Path(__file__).with_name("wave_interference.js"))

    with st.expander("Show equations"):
        st.latex(r"\text{loud: }\;\Delta r=n\lambda\qquad \text{quiet: }\;\Delta r=\left(n+\tfrac12\right)\lambda")
        st.latex(r"\psi(\mathbf r,t)=\sum_i A(r_i)\cos(kr_i-\omega t+\phi_i),\quad k=\frac{2\pi}{\lambda}")
        st.markdown("The loud and quiet conditions hold for two sources in phase.")
