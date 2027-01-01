from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Gravitational Waves")
    st.markdown("Let two black holes spiral together, and hunt for their signal.")

    show_canvas(Path(__file__).with_name("gravitational_waves.js"))

    with st.expander("Show equations"):
        st.latex(r"\mathcal M=\frac{(m_1m_2)^{3/5}}{(m_1+m_2)^{1/5}}")
        st.latex(r"\dot f=\frac{96}{5}\pi^{8/3}\left(\frac{G\mathcal M}{c^3}\right)^{5/3}f^{11/3}")
        st.latex(r"h=\frac4D\left(\frac{G\mathcal M}{c^2}\right)^{5/3}\left(\frac{\pi f}{c}\right)^{2/3}")
        st.markdown("The spiral uses the simplest (Newtonian) formula. The merger is a smooth join to the known ringing frequency of the final black hole, so it shows the right shape but is not a relativity simulation. Strain is for a pair seen face-on. Masses are as measured at the detector, which for GW150914 are slightly larger than at the source. The buttons use approximate published values.")
