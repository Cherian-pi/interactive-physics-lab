from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Standing Waves and Sound")
    st.markdown("Find the notes that make a string or a pipe sing.")

    show_canvas(Path(__file__).with_name("standing_waves.js"))

    with st.expander("Show equations"):
        st.latex(r"\text{string or open pipe:}\quad f_n=\frac{nv}{2L}")
        st.latex(r"\text{closed pipe:}\quad f_n=\frac{(2n-1)v}{4L}")
        st.latex(r"v_{\text{string}}=\sqrt{\frac{T}{\mu}}")
        st.markdown("The string has a mass of 1 g per metre. The motion is slowed down and exaggerated so you can see it. The small extra length that a real open pipe seems to have is left out.")
