from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Entropy and Diffusion")
    st.markdown("Mix two gases, and find out why they never unmix.")

    show_canvas(Path(__file__).with_name("diffusion.js"))

    with st.expander("Show equations"):
        st.latex(r"S=k\ln W")
        st.latex(r"W=\binom{N}{n_{\text{blue}}}\binom{N}{n_{\text{gold}}}")
        st.latex(r"P(\text{all unmixed})=\frac{1}{2^{2N}}")
        st.markdown("Entropy here only counts which half of the box each molecule is in, so it shows the part that comes from mixing. Molecules are hard discs of equal mass. The chance shown is for blue all on the left and gold all on the right.")
