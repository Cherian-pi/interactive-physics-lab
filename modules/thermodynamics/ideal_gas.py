from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("🔥 Ideal Gas and Kinetic Theory")
    st.markdown("Compress and heat a box of colliding particles, and watch pressure and temperature emerge from their motion.")

    show_canvas(Path(__file__).with_name("ideal_gas.js"))

    with st.expander("Show equations"):
        st.latex(r"PA=Nk_BT")
        st.latex(r"f(v)=\frac{mv}{k_BT}\,e^{-mv^2/2k_BT}")
        st.latex(r"TA=\text{constant}\quad(\text{slow, insulated change})")
        st.markdown("The gas is two-dimensional, so area replaces volume. The particles have a small size, so the measured pressure sits a few percent above the ideal value and rises as you compress.")
