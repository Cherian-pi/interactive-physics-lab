from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Collisions and Momentum")
    st.markdown("Throw two pucks together and see what is conserved and what is lost.")

    show_canvas(Path(__file__).with_name("collisions.js"))

    with st.expander("Show equations"):
        st.latex(r"m_1\mathbf{u}_1+m_2\mathbf{u}_2=m_1\mathbf{v}_1+m_2\mathbf{v}_2")
        st.latex(r"e=\frac{\text{speed of separation}}{\text{speed of approach}}\quad\text{(along the line of centres)}")
        st.latex(r"E_k=\tfrac12m_1v_1^2+\tfrac12m_2v_2^2")
        st.markdown("The pucks slide without friction. If they stick after an off-centre hit, the pair also spins, and that rotation is counted in the kinetic energy.")
