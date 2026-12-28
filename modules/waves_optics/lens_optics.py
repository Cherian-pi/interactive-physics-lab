from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("🔍 Lenses and Images")
    st.markdown("Drag the object, the focal point and the screen to see how a thin lens forms an image.")

    show_canvas(Path(__file__).with_name("lens_optics.js"))

    with st.expander("Show equations"):
        st.latex(r"\frac{1}{f}=\frac{1}{u}+\frac{1}{v}")
        st.latex(r"m=-\frac{v}{u}")
        st.markdown("Distances to real images are positive, and distances to virtual images are negative. The lens is treated as thin.")
