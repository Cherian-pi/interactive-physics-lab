from pathlib import Path

import streamlit as st

from utils.canvas import show_canvas


def run():
    st.title("Magnet and the Ising Model")
    st.markdown("Heat a magnet until it suddenly loses its magnetism.")

    show_canvas(Path(__file__).with_name("ising.js"))

    with st.expander("Show equations"):
        st.latex(r"E=-J\sum_{\langle ij\rangle}s_is_j-h\sum_is_i")
        st.latex(r"P(\text{flip})=\min\left(1,e^{-\Delta E/kT}\right)")
        st.latex(r"\frac{kT_c}{J}=\frac{2}{\ln(1+\sqrt2)}\approx2.269")
        st.markdown("A grid of 128 by 128 tiny magnets, each feeling only its four neighbours, updated with the Metropolis method. The edges wrap round. The iron temperature only scales the critical point to 1043 K, since real iron is three-dimensional and more complicated.")
