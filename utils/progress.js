const STORE = "physics-lab-progress";

function loadProgress() {
  try { return JSON.parse(localStorage.getItem(STORE)) || {}; } catch (err) { return {}; }
}

function saveProgress(sim, news) {
  if (!sim) return;
  try {
    const all = loadProgress();
    all[sim] = { ...all[sim], ...news };
    localStorage.setItem(STORE, JSON.stringify(all));
  } catch (err) { console.log("progress could not be saved"); }
}

function fitFrame(box) {
  try {
    window.frameElement.style.height = Math.ceil(box.getBoundingClientRect().height) + "px";
    window.frameElement.parentElement.style.height = "auto";
    window.frameElement.parentElement.style.flex = "0 0 auto";
  } catch (err) { console.log("frame height could not be set"); }
}
