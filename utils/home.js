const box = document.getElementById("home"), saved = loadProgress();
const done = Object.values(saved).reduce((n, s) => n + (s.challenges || []).length, 0);
const quizzes = Object.values(saved).filter(s => s.quiz !== undefined).length;

const plural = (n, word) => n + " " + word + (n === 1 ? "" : word.endsWith("z") ? "zes" : "s");
const text = document.createElement("span");
text.textContent = done || quizzes ? "Your progress: " + plural(done, "challenge") + " and " + plural(quizzes, "quiz") + " completed" : "Challenges you complete are saved in this browser.";
box.append(text);

if (done || quizzes) {
  const reset = document.createElement("button");
  reset.textContent = "Clear";
  reset.addEventListener("click", () => {
    if (reset.textContent === "Clear") { reset.textContent = "Clear everything?"; return; }
    localStorage.removeItem(STORE);
    window.parent.document.getElementById("lab-progress")?.remove();
    location.reload();
  });
  box.append(reset);
}

try {
  const page = window.parent.document, style = page.getElementById("lab-progress") || page.createElement("style");
  style.id = "lab-progress";
  style.textContent = Object.entries(saved).filter(([sim]) => SIMS.includes(sim)).map(([sim, s]) => {
    const parts = [];
    if (s.challenges?.length) parts.push("✓ " + s.challenges.length + " of " + s.total + " challenges");
    if (s.quiz !== undefined) parts.push("quiz " + s.quiz + "/3");
    return ".st-key-open_" + sim + "::before { content: '" + parts.join(", ") + "'; color: #2e8b57; font-size: 14px; }";
  }).join("\n");
  page.head.append(style);
} catch (err) { console.log("card progress could not be shown"); }
fitFrame(box);
