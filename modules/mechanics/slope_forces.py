from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Forces on a Slope")
    st.markdown("Tilt a ramp until the block slips, and see every force on it.")

    show_canvas(Path(__file__).with_name("slope_forces.js"))

    with st.expander("Show equations"):
        st.latex(r"\text{down the slope: }mg\sin\theta\qquad\text{into the slope: }mg\cos\theta")
        st.latex(r"F_{\text{still}}\le\mu_sN\qquad F_{\text{sliding}}=\mu_kN")
        st.latex(r"\tan\theta_{\text{slip}}=\mu_s")
        st.markdown("The block slides without tipping, and air resistance is left out. The grip values are the usual friction coefficients.")
