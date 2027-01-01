from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Heat Conduction")
    st.markdown("Paint hot and cold onto a plate and watch the heat spread.")

    show_canvas(Path(__file__).with_name("heat_conduction.js"))

    with st.expander("Show equations"):
        st.latex(r"\frac{\partial T}{\partial t}=\alpha\nabla^2T\qquad\alpha=\frac{k}{\rho c}")
        st.latex(r"q=-k\,\nabla T")
        st.markdown("The plate is 28 cm by 20 cm. No heat escapes from its edges or faces. Material values are typical ones at room temperature.")
