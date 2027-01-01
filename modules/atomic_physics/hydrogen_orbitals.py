from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Hydrogen Orbitals")
    st.markdown("Turn the electron clouds of hydrogen around and cut them open.")

    show_canvas(Path(__file__).with_name("hydrogen_orbitals.js"))

    with st.expander("Show equations"):
        st.latex(r"\psi_{nlm}(r,\theta,\phi)=R_{nl}(r)\,Y_{lm}(\theta,\phi)")
        st.latex(r"E_n=-\frac{13.6\ \text{eV}}{n^2}")
        st.latex(r"P(r)=r^2\,|R_{nl}(r)|^2")
        st.markdown("The real forms of the angular functions are used, as in chemistry textbooks. An orbital has n − l − 1 radial nodes and l angular nodes.")
