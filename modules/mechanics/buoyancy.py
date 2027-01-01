from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Buoyancy and Density")
    st.markdown("Drop a block into a liquid and see whether it sinks, floats or hovers.")

    show_canvas(Path(__file__).with_name("buoyancy.js"))

    with st.expander("Show equations"):
        st.latex(r"F_{\text{up}}=\rho_{\text{liquid}}\,V_{\text{displaced}}\,g")
        st.latex(r"\text{floats if}\;\;\rho_{\text{block}}<\rho_{\text{liquid}}")
        st.latex(r"\frac{V_{\text{submerged}}}{V}=\frac{\rho_{\text{block}}}{\rho_{\text{liquid}}}")
        st.markdown("Densities are typical room-temperature values. The block always stays upright.")
