from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Gyroscope")
    st.markdown("Spin a wheel and watch it refuse to fall.")

    show_canvas(Path(__file__).with_name("gyroscope.js"))

    with st.expander("Show equations"):
        st.latex(r"\vec\tau=\frac{d\vec L}{dt}")
        st.latex(r"\Omega\approx\frac{Mgl}{I\omega}")
        st.latex(r"I=MR^2\quad\text{(thin ring)}")
        st.markdown("The wheel is a thin ring of 300 g with a radius of 5 cm, on a light arm. The full equations of motion are solved, including the nodding, with no friction. A real gyroscope slowly loses spin and drops.")
