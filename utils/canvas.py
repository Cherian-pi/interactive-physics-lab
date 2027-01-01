from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

BASE = Path(__file__).parent


def show_canvas(script_path, height=500):
    css = (BASE / "canvas.css").read_text(encoding="utf-8")
    base_js = (BASE / "canvas.js").read_text(encoding="utf-8")
    sim_js = Path(script_path).read_text(encoding="utf-8")

    page = f"""
    <style>{css}</style>
    <div id="lab">
      <div id="stage">
        <canvas id="view"></canvas>
        <div id="buttons"></div>
        <div id="readouts"></div>
      </div>
      <div id="panel">
        <div id="controls"></div>
        <div id="challenges"></div>
      </div>
    </div>
    <script>const SIM = "{st.session_state.get("link", "")}";</script>
    <script>{(BASE / "progress.js").read_text(encoding="utf-8")}</script>
    <script>{base_js}</script>
    <script>{sim_js}</script>
    """
    components.html(page, height=height, scrolling=True)
