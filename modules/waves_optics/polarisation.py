from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Polarisation")
    st.markdown("Turn filters to block light, then bring it back with one more.")

    show_canvas(Path(__file__).with_name("polarisation.js"))

    with st.expander("Show equations"):
        st.latex(r"I=I_0\cos^2\theta")
        st.latex(r"I=\tfrac12I_0\cos^{2N}\!\left(\frac{90^\circ}{N}\right)\quad\text{(N equal steps)}")
        st.latex(r"\alpha=[\alpha]\,l\,c\quad\text{(sugar)}")
        st.markdown("Filters are perfect. Sugar uses the known value for sucrose at 589 nm, 66.5° per decimetre for 1 g/ml, with a simple rule for other colours. Each layer of tape is given a delay of 140 nm, which is a typical guess. The screen is drawn twice as bright as it would be, so colours are easier to see.")
