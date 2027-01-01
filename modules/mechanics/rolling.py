from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Rolling Race")
    st.markdown("Send four round objects down a slope and see which one wins.")

    show_canvas(Path(__file__).with_name("rolling.js"))

    with st.expander("Show equations"):
        st.latex(r"a=\frac{g\sin\theta}{1+k}\qquad I=kmR^2")
        st.latex(r"\text{ball }k=\tfrac25\quad\text{disc }\tfrac12\quad\text{hollow ball }\tfrac23\quad\text{hoop }1")
        st.latex(r"\text{no slipping if}\quad\mu\ge\frac{k}{1+k}\tan\theta")
        st.markdown("Static and sliding friction are taken as equal, and air resistance is left out.")
