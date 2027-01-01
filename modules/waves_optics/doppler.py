from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Doppler Effect")
    st.markdown("Send a sound source past a listener, up to and beyond the speed of sound.")

    show_canvas(Path(__file__).with_name("doppler.js"))

    with st.expander("Show equations"):
        st.latex(r"f'=\frac{f}{1-\dfrac{v_s}{c}\cos\theta}")
        st.latex(r"\sin\theta_{\text{shock}}=\frac{c}{v_s}=\frac{1}{M}")
        st.markdown("The speed of sound is 340 m/s and the listener stays still. The angle θ is measured at the moment the sound left the source. The rings are drawn much further apart than real wave crests.")
