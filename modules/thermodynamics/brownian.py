from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Brownian Motion")
    st.markdown("Watch grains jitter, and use them to prove that atoms are real.")

    show_canvas(Path(__file__).with_name("brownian.js"))

    with st.expander("Show equations"):
        st.latex(r"\langle r^2\rangle=4Dt")
        st.latex(r"D=\frac{k_BT}{6\pi\eta a}")
        st.markdown("The microscope view uses the spread rate from the Stokes and Einstein formula, then measures it back from the tracks, as Perrin did with real grains. In air, the formula is only rough for grains smaller than about 1 µm. The close-up is a separate model in which discs really collide.")
