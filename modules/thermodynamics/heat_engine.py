from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Heat Engine")
    st.markdown("Run a gas around a cycle, or draw your own, and see how much heat becomes work.")

    show_canvas(Path(__file__).with_name("heat_engine.js"))

    with st.expander("Show equations"):
        st.latex(r"W=\oint P\,dV,\qquad Q=\Delta U+W")
        st.latex(r"\eta=\frac{W}{Q_{\text{in}}}\le 1-\frac{T_c}{T_h}")
        st.latex(r"\eta_{\text{Otto}}=1-r^{\,1-\gamma}")
        st.markdown("The gas is ideal, with 0.1 mol in the cylinder. The Stirling engine has no regenerator, so its efficiency is below the Carnot limit.")
