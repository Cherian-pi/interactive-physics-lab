from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Nuclear Fusion")
    st.markdown("Heat a deuterium and tritium plasma until it burns by itself.")

    show_canvas(Path(__file__).with_name("nuclear_fusion.js"))

    with st.expander("Show equations"):
        st.latex(r"{}^2\text{H}+{}^3\text{H}\rightarrow{}^4\text{He}\,(3.5\ \text{MeV})+n\,(14.1\ \text{MeV})")
        st.latex(r"P_{\text{fusion}}=\tfrac14n^2\langle\sigma v\rangle E")
        st.latex(r"\frac{d}{dt}\left(3nk_BT\right)=P_\alpha+P_{\text{heat}}-P_{\text{X-ray}}-\frac{3nk_BT}{\tau}")
        st.markdown("Reaction rates use the Bosch and Hale (1992) fit. The plasma is treated as uniform, half deuterium and half tritium, with no impurities, no fuel used up and a fixed confinement time. Real reactors are harder. The particles are drawn for illustration only.")
