from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Capacitors")
    st.markdown("Charge two plates, pull them apart, and try not to make a spark.")

    show_canvas(Path(__file__).with_name("capacitor.js"))

    with st.expander("Show equations"):
        st.latex(r"C=\frac{\varepsilon_0\varepsilon_rA}{d}\qquad Q=CV")
        st.latex(r"V(t)=V_0\left(1-e^{-t/RC}\right)")
        st.latex(r"E=\tfrac12QV")
        st.markdown("The field is taken as even between the plates, with no spreading at the edges. Breakdown values are typical ones and vary a lot in practice. The bulb is drawn brighter than such a small charge could light it.")
