from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Rutherford Scattering")
    st.markdown("Fire alpha particles at an atom and find out what is inside it.")

    show_canvas(Path(__file__).with_name("rutherford_scattering.js"))

    with st.expander("Show equations"):
        st.latex(r"d=\frac{2Ze^2}{4\pi\varepsilon_0E}")
        st.latex(r"b=\frac{d}{2}\cot\frac{\theta}{2}")
        st.latex(r"\frac{d\sigma}{d\Omega}=\left(\frac{d}{4}\right)^2\frac{1}{\sin^4(\theta/2)}")
        st.markdown("Here d is the closest approach in a head-on hit and b is the aim distance. The nucleus is treated as fixed, and the electrons are ignored because they are far too light to deflect an alpha.")
