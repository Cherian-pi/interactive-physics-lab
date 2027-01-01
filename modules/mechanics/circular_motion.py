from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Circular Motion")
    st.markdown("Take a banked bend, then a roller coaster loop, without losing grip.")

    show_canvas(Path(__file__).with_name("circular_motion.js"))

    with st.expander("Show equations"):
        st.latex(r"F=\frac{mv^2}{r}")
        st.latex(r"v_{\text{max}}^2=rg\,\frac{\tan\beta+\mu}{1-\mu\tan\beta}")
        st.latex(r"h_{\text{min}}=\tfrac52R\quad\text{(loop)}")
        st.markdown("The car is treated as a single point, so it cannot roll over. The loop has no friction. Real roller coasters use teardrop loops, because a round one pushes riders with about 6 g at the bottom.")
