import json
import random
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

BASE = Path(__file__).parent
ROOT = BASE.parent


@st.cache_data
def load_questions():
    sims = {}
    for line in (ROOT / "content" / "questions.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            sim = sims[line[2:].strip()] = {"quiz": [], "worksheet": []}
        elif line.startswith("? "):
            question, *options, why = line[2:].split(" | ")
            answer = options[0]
            random.Random(question).shuffle(options)
            sim["quiz"].append({"question": question, "options": options, "answer": answer, "why": why})
        elif line.startswith("- "):
            sim["worksheet"].append(line[2:].split(" => "))
    return sims


def read(name):
    return (BASE / name).read_text(encoding="utf-8")


def show_learning(sim, name):
    questions = load_questions().get(sim)
    if not questions:
        print(f"questions for {sim} could not be loaded")
        return

    components.html(
        f"""
        <style>{read("canvas.css")}{read("quiz.css")}</style>
        <div id="quiz"></div>
        <script>const SIM = {json.dumps(sim)}, QUIZ = {json.dumps(questions["quiz"])};</script>
        <script>{read("progress.js")}</script>
        <script>{read("quiz.js")}</script>
        """,
        height=460,
        scrolling=True,
    )

    worksheet = ROOT / "assets" / "worksheets" / f"{sim}.pdf"
    if worksheet.exists():
        st.download_button("Worksheet to print (PDF)", worksheet.read_bytes(), file_name=f"{sim}-worksheet.pdf", mime="application/pdf", on_click="ignore")


def show_progress():
    components.html(
        f"""
        <style>
          body {{ margin: 0; font: 15px/1.5 "Source Sans Pro", system-ui, sans-serif; color: #2e8b57; }}
          #home {{ display: flex; flex-wrap: wrap; align-items: center; gap: 12px; padding: 4px 0; }}
          button {{ font: inherit; font-size: 13px; background: none; border: 1px solid #b8c0cc; border-radius: 6px; padding: 2px 10px; color: #5a6472; cursor: pointer; }}
        </style>
        <div id="home"></div>
        <script>const SIMS = {json.dumps(list(load_questions()))};</script>
        <script>{read("progress.js")}</script>
        <script>{read("home.js")}</script>
        """,
        height=36,
    )
