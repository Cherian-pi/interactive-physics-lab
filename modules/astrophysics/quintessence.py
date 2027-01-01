from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Dark Energy and Quintessence")
    st.markdown("Let a field roll down an energy landscape and see how it drives the universe.")

    show_canvas(Path(__file__).with_name("quintessence.js"))

    with st.expander("Show equations"):
        st.latex(r"\ddot\phi+3H\dot\phi+\frac{dV}{d\phi}=0")
        st.latex(r"w=\frac{\tfrac12\dot\phi^2-V}{\tfrac12\dot\phi^2+V}")
        st.latex(r"w(a)=w_0+w_a(1-a)")
        st.markdown("Space is flat and the field starts at rest when the universe was 1% of its present size. The height of the landscape is set so that everything adds up today. The straight line is fitted to w(a) from half the present size until now, which is a simple stand-in for a proper fit to data. The crosses are the DESI DR2 results combined with the CMB and supernovae (arXiv:2503.14738).")
