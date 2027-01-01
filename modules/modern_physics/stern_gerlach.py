from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Electron Spin")
    st.markdown("Send atoms through magnets and find that spin has only two answers.")

    show_canvas(Path(__file__).with_name("stern_gerlach.js"))

    with st.expander("Show equations"):
        st.latex(r"P(\text{up})=\cos^2\frac{\theta}{2}")
        st.latex(r"|\theta\rangle=\cos\tfrac{\theta}{2}\,|\!\uparrow\rangle+\sin\tfrac{\theta}{2}\,|\!\downarrow\rangle")
        st.latex(r"S_z=\pm\frac{\hbar}{2}")
        st.markdown("This is the Stern and Gerlach experiment of 1922, for atoms with a single outer electron such as silver. Beams are always drawn splitting up and down the page, whichever way the magnet is turned. Joining two beams perfectly is very hard in a real laboratory.")
