from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Electromagnetic Induction")
    st.markdown("Move a magnet through a coil to make electricity.")

    show_canvas(Path(__file__).with_name("induction.js"))

    with st.expander("Show equations"):
        st.latex(r"\varepsilon=-N\frac{d\Phi}{dt}")
        st.latex(r"N\Phi(z)=\frac{\mu_0 N m R^2}{2\left(R^2+z^2\right)^{3/2}}")
        st.latex(r"I=\frac{\varepsilon}{R_{\text{load}}}")
        st.markdown("The magnet is treated as a small dipole on the axis of the coil. The effect of the induced current on the magnet is shown by its direction only.")
