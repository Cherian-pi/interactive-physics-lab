from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Magnetic Fields")
    st.markdown("Place currents and see the magnetic field they make.")

    show_canvas(Path(__file__).with_name("magnetic_fields.js"))

    with st.expander("Show equations"):
        st.latex(r"B=\frac{\mu_0I}{2\pi r}\quad\text{(straight wire)}")
        st.latex(r"B\approx\mu_0\frac{N}{L}I\quad\text{(inside a long coil)}")
        st.latex(r"\frac{F}{L}=\frac{\mu_0I_1I_2}{2\pi d}")
        st.markdown("Wires are treated as endless and very thin. A coil is a row of separate circular loops, worked out exactly. Earth has its own field of about 50 µT, which is left out here. Lines are closer together where the field is stronger.")
