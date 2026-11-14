// The project bin, left of the frame: what the project has to put on the
// timeline. Scenes (editing.js draws them), Scripts and Sounds; each is
// dragged onto a track.
//
// Scripts: every scene's script (scripts/<Scene>.txt, ADR-0004): its
// scene, how many sections and how many of them are recorded. A script
// is on the timeline wherever its scene's clips are, under them.
// Clicking one opens it in the Script tab; "+ New" writes one for a scene
// that has none.
//
// Sounds: the sound files in assets/audio/; drag one onto an audio track.
// "+ Import" adds files from the computer (they are copied into the
// project); dropping files from the desktop onto a track does too.

import { openScript } from "./scriptview.js";
import { say } from "./editing.js";

export const SOUND_TYPE = "application/x-manimx-sound";

let page = null;
let scripts = []; // /api/scripts
let sounds = []; // /api/sounds

const elements = {
  scripts: document.getElementById("script-list"),
  sounds: document.getElementById("sound-list"),
  newScript: document.getElementById("new-script"),
  importSound: document.getElementById("import-sound"),
  soundFile: document.getElementById("sound-file"),
};

export function initBin(shared) {
  page = shared;
  elements.newScript.addEventListener("click", () => openScript(null));
  elements.importSound.addEventListener("click", () => elements.soundFile.click());
  elements.soundFile.addEventListener("change", async () => {
    for (const file of elements.soundFile.files) await uploadSound(file, file.name);
    elements.soundFile.value = "";
    refreshBin();
  });
}

/** The scripts as last fetched (scriptview.js reads them). */
export const projectScripts = () => scripts;

/** Fetch the scripts and sounds again and draw them (after every change of the timeline). */
const shown = { scripts: null, sounds: null }; // the answers the lists show

export async function refreshBin() {
  if (!page.state.timeline?.editable) return;
  const [scriptAnswer, soundAnswer] = await Promise.all([fetch("/api/scripts"), fetch("/api/sounds")]);
  const scriptText = scriptAnswer.ok ? await scriptAnswer.text() : shown.scripts;
  const soundText = soundAnswer.ok ? await soundAnswer.text() : shown.sounds;
  // Built again only when they changed: an edit elsewhere leaves the lists (and their scroll) alone.
  if (scriptText !== shown.scripts) {
    shown.scripts = scriptText;
    scripts = JSON.parse(scriptText);
    drawScripts();
  }
  if (soundText !== shown.sounds) {
    shown.sounds = soundText;
    sounds = JSON.parse(soundText);
    drawSounds();
  }
  document.dispatchEvent(new CustomEvent("manimx:scripts"));
}

/** Upload a sound file into assets/audio/; its path in the project, or null. */
export async function uploadSound(blob, name) {
  say(`Copying ${name} into the project…`);
  try {
    const response = await fetch(`/api/asset?name=${encodeURIComponent(name)}`, { method: "POST", body: blob });
    const answer = await response.json();
    if (!response.ok) throw new Error(answer.error);
    say(`${name} is in the project's sounds.`);
    return answer.file;
  } catch (error) {
    say(`${name}: ${error.message}`, true);
    return null;
  }
}

function drawScripts() {
  elements.scripts.replaceChildren();
  if (!scripts.length) {
    const empty = document.createElement("p");
    empty.className = "hint";
    empty.textContent = "No script yet. Write what is said over a scene: it shows under the scene's clips.";
    elements.scripts.append(empty);
    return;
  }
  const list = document.createElement("ul");
  list.className = "bin-list";
  for (const script of scripts) {
    const item = document.createElement("li");
    item.className = "bin-script-name";
    item.title = "Open in the Script tab";
    const name = document.createElement("span");
    name.textContent = script.scene;
    const count = document.createElement("span");
    count.className = "count";
    if (script.error) {
      count.textContent = "!";
      item.title = script.error;
    } else {
      const recorded = script.sections.filter((section) => section.take).length;
      count.textContent = `${script.sections.length} §${recorded ? ` · ● ${recorded}` : ""}`;
      count.title = `${script.sections.length} sections, ${recorded} recorded`;
    }
    item.append(name, count);
    item.addEventListener("click", () => openScript(script.scene));
    list.append(item);
  }
  elements.scripts.append(list);
}

function drawSounds() {
  elements.sounds.replaceChildren();
  if (!sounds.length) {
    const empty = document.createElement("li");
    empty.className = "hint";
    empty.textContent = "Import music or effects, or drop sound files onto an audio track.";
    elements.sounds.append(empty);
    return;
  }
  for (const sound of sounds) {
    const item = document.createElement("li");
    item.draggable = true;
    const name = document.createElement("span");
    name.className = "part-title";
    name.textContent = sound.name;
    const count = document.createElement("span");
    count.className = "count";
    count.textContent = sound.clips ? `×${sound.clips}` : "";
    item.append(name, count);
    item.title = `${sound.file}: drag onto an audio track`;
    item.addEventListener("dragstart", (event) => {
      event.dataTransfer.setData(SOUND_TYPE, sound.file);
      event.dataTransfer.effectAllowed = "copy";
    });
    elements.sounds.append(item);
  }
}
