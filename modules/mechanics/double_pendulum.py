from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("🌀 Double Pendulum and Chaos")
    st.markdown("Two pendulums start almost identically. Drag a bob, let go, and see how long they agree.")

    show_canvas(Path(__file__).with_name("double_pendulum.js"))

    with st.expander("Show equations"):
        st.latex(r"E=\tfrac12(m_1+m_2)l_1^2\dot\theta_1^2+\tfrac12 m_2l_2^2\dot\theta_2^2+m_2l_1l_2\dot\theta_1\dot\theta_2\cos(\theta_1-\theta_2)-(m_1+m_2)gl_1\cos\theta_1-m_2gl_2\cos\theta_2")
        st.latex(r"\delta(t)\approx\delta_0e^{\lambda t}")
        st.markdown("The motion is solved with fourth-order Runge-Kutta. The energy drift readout shows the numerical error.")
