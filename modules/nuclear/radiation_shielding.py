from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Radiation Shielding")
    st.markdown("Put materials in front of a radioactive source and listen to the counter.")

    show_canvas(Path(__file__).with_name("radiation_shielding.js"))

    with st.expander("Show equations"):
        st.latex(r"I=I_0e^{-\mu x}\quad\text{(gamma)}")
        st.latex(r"x_{1/2}=\frac{\ln2}{\mu}")
        st.latex(r"\text{fraction reaching the counter}=\frac12\left(1-\frac{d}{\sqrt{d^2+a^2}}\right)")
        st.markdown("Gamma values are for 662 keV. Beta uses standard empirical formulas for strontium-90 with its daughter yttrium-90. Alpha ranges are approximate. The counter is assumed to catch every particle that reaches it, and scattering and X-rays made in the shield are left out.")
