from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Refraction and Prisms")
    st.markdown("Shine a ray into glass, water or diamond, and split white light into colours.")

    show_canvas(Path(__file__).with_name("refraction.js"))

    with st.expander("Show equations"):
        st.latex(r"n_1\sin\theta_1=n_2\sin\theta_2")
        st.latex(r"\theta_{\text{critical}}=\sin^{-1}\frac{1}{n}")
        st.latex(r"n(\lambda)=A+\frac{B}{\lambda^2}")
        st.markdown("White light is drawn as nine colours. The share of light reflected at each surface comes from the Fresnel equations for unpolarised light.")
