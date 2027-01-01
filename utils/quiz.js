const box = document.getElementById("quiz");
let right = 0, answered = 0;

function add(parent, tag, text, cls) {
  const el = document.createElement(tag);
  if (text) el.textContent = text;
  if (cls) el.className = cls;
  parent.append(el);
  return el;
}

function begin() {
  box.innerHTML = "";
  right = answered = 0;
  const best = loadProgress()[SIM]?.quiz;
  add(box, "h3", "Quick quiz");
  if (best !== undefined) add(box, "p", "Your best score: " + best + " out of " + QUIZ.length, "best");
  QUIZ.forEach((q, n) => {
    const card = add(box, "div", "", "question");
    add(card, "p", n + 1 + ". " + q.question);
    const row = add(card, "div", "", "answers"), note = add(card, "p", "", "why");
    note.setAttribute("aria-live", "polite");
    q.options.forEach(option => {
      const b = add(row, "button", option);
      b.addEventListener("click", () => {
        const good = option === q.answer;
        [...row.children].forEach(o => { o.disabled = true; if (o.textContent === q.answer) o.classList.add("right"); });
        if (!good) b.classList.add("wrong");
        note.textContent = (good ? "Correct. " : "Not quite. ") + q.why;
        right += good; answered++;
        if (answered === QUIZ.length) finish();
        fitFrame(box);
      });
    });
  });
  fitFrame(box);
}

function finish() {
  saveProgress(SIM, { quiz: Math.max(right, loadProgress()[SIM]?.quiz || 0) });
  const end = add(box, "div", "", "end");
  add(end, "b", "You got " + right + " out of " + QUIZ.length + ".");
  add(end, "button", "Try again").addEventListener("click", begin);
}

begin();
window.addEventListener("resize", () => fitFrame(box));
