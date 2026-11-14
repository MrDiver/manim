// The Script tab: writing what is said over a scene (ADR-0004), next to
// the Preview tab.
//
// Pick a scene and write in the big text box: each line is a section,
// shown under the scene's clips on the timeline. The text is saved as you
// write (a moment after the last key; Ctrl+Z undoes it like any edit):
// sections keep their places and takes, a new line goes right after the
// section before it. Below the text, every section: its place, length,
// which words count (script or audio) and whether it is recorded, with
// buttons to record it, spread its words and fit its length. The timeline
// stays below the tab, so the sections show while you write.

import { projectScripts, refreshBin } from "./bin.js";
import { button, post } from "./editing.js";
import { recordSections } from "./recording.js";
import { showCode } from "./codeview.js";

const SAVE_DELAY = 700; // ms after the last key
let page = null;
let current = null; // the scene whose script is shown
let timer = null;

const elements = {
  tabs: document.querySelector(".tabs"),
  preview: document.getElementById("tab-preview"),
  script: document.getElementById("tab-script"),
  code: document.getElementById("tab-code"),
  codeView: document.getElementById("code-view"),
  stage: document.getElementById("stage"),
  view: document.getElementById("script-view"),
};

export function initScriptView(shared) {
  page = shared;
  elements.preview.addEventListener("click", () => showTab("preview"));
  elements.script.addEventListener("click", () => showTab("script"));
  elements.code.addEventListener("click", () => showTab("code"));
  document.addEventListener("manimx:scripts", () => {
    if (!elements.view.hidden) draw();
  });
}

/** Called when the timeline loaded: the tabs exist only where the project can be edited. */
export function scriptViewLoaded() {
  elements.tabs.hidden = !page.state.timeline.editable;
}

/** Show scene `scene`'s script in the Script tab (null: pick a scene). */
export function openScript(scene) {
  current = scene;
  showTab("script");
}

/** Show the Preview, Script or Code tab (codeview.js). */
function showTab(tab) {
  const script = tab === "script";
  elements.preview.setAttribute("aria-selected", String(tab === "preview"));
  elements.script.setAttribute("aria-selected", String(script));
  elements.code.setAttribute("aria-selected", String(tab === "code"));
  elements.stage.hidden = tab !== "preview";
  elements.view.hidden = !script;
  elements.codeView.hidden = tab !== "code";
  if (tab === "code") showCode();
  if (script) {
    current ??= projectScripts()[0]?.scene ?? null;
    draw();
  }
}

/** The project's scenes, by name (/api/scenes). */
async function sceneNames() {
  const response = await fetch("/api/scenes");
  return response.ok ? (await response.json()).map((scene) => scene.name) : [];
}

async function draw() {
  const script = projectScripts().find((item) => item.scene === current) ?? null;
  const text = elements.view.querySelector("textarea");
  if (text && document.activeElement === text && text.dataset.scene === current) {
    drawSections(script); // writing: keep the text box as it is, only the sections follow
    return;
  }
  const scenes = await sceneNames();
  elements.view.replaceChildren();
  const head = document.createElement("div");
  head.className = "script-head";
  const picker = document.createElement("select");
  picker.title = "The scene whose script to write";
  const written = new Set(projectScripts().map((item) => item.scene));
  picker.append(new Option("Pick a scene…", "", false, current === null));
  for (const name of scenes) picker.append(new Option(`${name}${written.has(name) ? "" : " (no script)"}`, name, false, name === current));
  picker.addEventListener("change", () => {
    current = picker.value || null;
    draw();
  });
  const status = document.createElement("span");
  status.className = "script-status";
  head.append(picker, status);
  if (script !== null) {
    const remove = button("Delete script", () => {
      if (confirm(`Delete the script of ${script.scene}? Its recordings stay in the project's sounds.`)) post("/api/script", { scene: script.scene, delete: true });
    });
    remove.className = "danger";
    head.append(remove);
  }
  elements.view.append(head);
  if (current === null) return;
  const area = document.createElement("textarea");
  area.className = "script-text";
  area.spellcheck = true;
  area.dataset.scene = current;
  area.value = script?.text ?? "";
  area.placeholder = `Write what is said over ${current}, a line per section.`;
  area.addEventListener("input", () => {
    status.textContent = "Not saved yet…";
    clearTimeout(timer);
    const scene = current;
    timer = setTimeout(() => save(area.value, scene, status), SAVE_DELAY);
  });
  const help = document.createElement("p");
  help.className = "hint";
  help.textContent = `Every line is a section under ${current}'s clips. Its words are events of the clip by name ("square", then "square.2"): a scene's retime("square") follows them.`;
  const sections = document.createElement("div");
  sections.className = "script-parts";
  elements.view.append(area, help, sections);
  if (script) drawSections(script);
}

async function save(text, scene, status) {
  status.textContent = "Saving…";
  if (await post("/api/script", { scene, text })) {
    status.textContent = "Saved";
    await refreshBin();
  } else {
    status.textContent = "Not saved";
  }
}

function drawSections(script) {
  const box = elements.view.querySelector(".script-parts");
  if (!box || !script) return;
  box.replaceChildren();
  const heading = document.createElement("h3");
  heading.textContent = "Sections";
  box.append(heading);
  const clipIndex = page.state.timeline.clips.findIndex((clip) => clip.entry?.scene === script.scene);
  for (const section of script.sections) {
    const row = document.createElement("div");
    row.className = "script-part";
    const title = document.createElement("span");
    title.className = "part-title";
    title.textContent = `${section.id}. ${section.text}`;
    const facts = document.createElement("span");
    facts.className = "hint";
    facts.textContent = [
      `at ${formatTime(section.start)}`,
      `${section.length.toFixed(1)} s`,
      section.take ? "recorded" : "not recorded",
      `${section.counts} words count`,
    ].join(" · ");
    row.append(title, facts);
    const change = (name, extra = {}) => post("/api/script/change", { scene: script.scene, change: name, section: section.id, ...extra });
    if (clipIndex >= 0) row.append(button("Record", () => recordSections(clipIndex, script.scene, [section.id])));
    if (section.audio) row.append(button(section.counts === "audio" ? "Use script words" : "Use audio words", () => change("choose", { track: section.counts === "audio" ? "script" : "audio" })));
    row.append(button("Spread words", () => change("spread_words")), button("Fit length", () => change("fit_length")));
    box.append(row);
  }
  if (clipIndex >= 0 && script.sections.length > 1) {
    box.append(button("Record all in one go", () => recordSections(clipIndex, script.scene, script.sections.map((section) => section.id))));
  }
}

export function formatTime(seconds) {
  const minutes = Math.floor(seconds / 60);
  return `${minutes}:${(seconds - minutes * 60).toFixed(1).padStart(4, "0")}`;
}
