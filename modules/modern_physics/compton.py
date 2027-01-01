from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Compton Scattering")
    st.markdown("Bounce X-rays off electrons and show that light comes in packets.")

    show_canvas(Path(__file__).with_name("compton.js"))

    with st.expander("Show equations"):
        st.latex(r"\lambda'-\lambda=\frac{h}{m_ec}(1-\cos\theta)")
        st.latex(r"E'=\frac{E}{1+\frac{E}{m_ec^2}(1-\cos\theta)}")
        st.markdown("Directions follow the Klein and Nishina formula for free electrons. The unmoved peak is added in a simple way, and its size is only a rough guide. Each photon scatters once.")
