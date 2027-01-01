from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Galaxy Rotation Curves")
    st.markdown("Find out why the edge of a galaxy turns so fast.")

    show_canvas(Path(__file__).with_name("rotation_curves.js"))

    with st.expander("Show equations"):
        st.latex(r"v^2=v_{\text{stars}}^2+v_{\text{gas}}^2+v_{\text{halo}}^2")
        st.latex(r"v_{\text{halo}}^2=\frac{GM(<r)}{r}\qquad\rho=\frac{\rho_s}{(r/r_s)(1+r/r_s)^2}")
        st.latex(r"\text{MOND:}\quad g=\frac{g_N}{2}\left(1+\sqrt{1+\frac{4a_0}{g_N}}\right)")
        st.markdown("Stars are an exponential disc with a scale of 3.7 kpc. The gas is modelled as a second disc with a scale of 11 kpc, which is a rough choice. Both explanations can fit this one galaxy. The wider case for dark matter also rests on galaxy clusters, lensing and the CMB. Data: Karukes, Salucci and Gentile (2015), arXiv:1503.04049, Table 1.")
