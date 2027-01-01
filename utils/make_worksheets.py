"""Run this after changing content/questions.txt:
    pip install "reportlab<5"
    python utils/make_worksheets.py
"""
import re
from pathlib import Path

import matplotlib
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).parent.parent
FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
WIDTH, HEIGHT = A4
LEFT, RIGHT = 50, WIDTH - 50

pdfmetrics.registerFont(TTFont("Text", FONTS / "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("Bold", FONTS / "DejaVuSans-Bold.ttf"))
question_style = ParagraphStyle("question", fontName="Text", fontSize=11, leading=15)
answer_style = ParagraphStyle("answer", fontName="Text", fontSize=10, leading=13)


def safe(text):
    return text.replace("&", "&amp;").replace("<", "&lt;")


def load():
    sims = {}
    for line in (ROOT / "content" / "questions.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            sims[line[2:].strip()] = rows = []
        elif line.startswith("- "):
            rows.append(line[2:].split(" => "))
    return sims


NAMES = {n.lower().replace(" ", "-"): n for n in re.findall(r'^ {8}"([^"]+)": \(', (ROOT / "app.py").read_text(encoding="utf-8"), re.M)}


def make(sim, rows, folder):
    page = Canvas(str(folder / f"{sim}.pdf"), pagesize=A4, invariant=1)
    name = NAMES[sim]
    page.setTitle(f"{name} worksheet")

    page.setFont("Bold", 19)
    page.drawString(LEFT, HEIGHT - 62, name)
    page.setFont("Text", 10)
    link = f"interactivephysicslab.com/?sim={sim}"
    page.drawString(LEFT, HEIGHT - 82, "Open the simulation at")
    page.setFillColorRGB(0.1, 0.35, 0.65)
    page.drawString(LEFT + 122, HEIGHT - 82, link)
    page.linkURL(f"https://{link}", (LEFT + 122, HEIGHT - 86, RIGHT, HEIGHT - 70))
    page.setFillColorRGB(0, 0, 0)
    page.drawString(LEFT, HEIGHT - 112, "Name ______________________________     Date ________________")

    answers = [Paragraph(f"<b>{i}.</b> {safe(a)}", answer_style) for i, (_, a) in enumerate(rows, 1)]
    answer_height = sum(p.wrap(RIGHT - LEFT, 400)[1] + 3 for p in answers) + 22
    bottom = 40 + answer_height

    questions = [Paragraph(f"<b>{i}.</b> {safe(q)}", question_style) for i, (q, _) in enumerate(rows, 1)]
    heights = [p.wrap(RIGHT - LEFT, 400)[1] for p in questions]
    top = HEIGHT - 138
    room = (top - bottom - 20 - sum(heights)) / len(rows)
    page.setLineWidth(0.5)
    for paragraph, height in zip(questions, heights):
        paragraph.drawOn(page, LEFT, top - height)
        page.setStrokeColorRGB(0.72, 0.72, 0.72)
        y = top - height - 26
        while y > top - height - room + 14:
            page.line(LEFT, y, RIGHT, y)
            y -= 23
        top -= height + room

    page.setStrokeColorRGB(0.4, 0.4, 0.4)
    page.setDash(4, 3)
    page.line(LEFT, bottom + 6, RIGHT, bottom + 6)
    page.setDash()
    page.setFont("Bold", 10)
    page.drawString(LEFT, bottom - 10, "Answers (fold under or cut off before handing out)")
    y = bottom - 18
    for paragraph in answers:
        height = paragraph.wrap(RIGHT - LEFT, 400)[1]
        paragraph.drawOn(page, LEFT, y - height)
        y -= height + 3
    page.showPage()
    page.save()


folder = ROOT / "assets" / "worksheets"
folder.mkdir(parents=True, exist_ok=True)
for sim, rows in load().items():
    make(sim, rows, folder)
print("worksheets made:", len(list(folder.glob("*.pdf"))))
