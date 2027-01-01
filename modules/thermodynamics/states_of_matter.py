from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("States of Matter")
    st.markdown("Heat a block of molecules until it melts and boils.")

    show_canvas(Path(__file__).with_name("states_of_matter.js"))

    with st.expander("Show equations"):
        st.latex(r"U(r)=4\varepsilon\left[\left(\frac{\sigma}{r}\right)^{12}-\left(\frac{\sigma}{r}\right)^{6}\right]")
        st.latex(r"k_BT=\frac{1}{N}\sum\tfrac12mv^2\quad\text{(two dimensions)}")
        st.markdown("Every molecule feels the Lennard-Jones force of its neighbours, and nothing else tells it to be solid, liquid or gas. The box holds only 135 molecules in two dimensions, so melting and boiling are spread over a range of temperatures.")
