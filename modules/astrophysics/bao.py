from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Baryon Acoustic Oscillations")
    st.markdown("Follow a sound wave from the Big Bang to a map of galaxies, then use it to measure the universe.")

    show_canvas(Path(__file__).with_name("bao.js"))

    with st.expander("Show equations"):
        st.latex(r"r_s=\int_0^{t}\frac{c_s\,dt}{a}\qquad c_s=\frac{c}{\sqrt{3(1+R)}}")
        st.latex(r"\frac{D_M}{r_d}\qquad\frac{D_H}{r_d}=\frac{c}{H(z)\,r_d}")
        st.latex(r"\chi^2=\Delta^T C^{-1}\Delta")
        st.markdown("The points are the 13 DESI DR2 measurements, used with their published covariance. Space is flat and dark energy is a cosmological constant. The ruler length in step 3 uses the scaling formula given by the DESI team. The galaxy map in step 2 is made up.")
