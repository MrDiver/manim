// Recording sections of a scene's script, and the teleprompter that shows
// what to say (ADR-0004).
//
// The teleprompter (the Teleprompter button, or T) shows over the frame
// what the scripts of the clips on the timeline say: the sentence that is
// due large, the one after it smaller, each appearing a moment before its
// first word is due (the setting voice.lead) so it can be read ahead; the
// word that is due lights up. Words are where the track that counts puts
// them (script or audio words, per section).
//
// Recording: right-click a section (or several selected ones) → "Record".
// The microphone opens and records from then on; playback starts a few
// seconds before the first section (voice.countdown) while 3, 2, 1 counts
// down over the frame, then the sections' sentences show as they are due.
// Press ● (or R) to stop, Escape throws the take away. The take is copied
// into the project and becomes one take under those sections, kept whole
// (POST /api/script/take); Whisper finds their words in it, which count
// from then on. One undo puts the plan back.
//
// Headphones keep the timeline's sound out of the microphone.

import { uploadSound } from "./bin.js";
import { say } from "./editing.js";
import { bindButton, defineCommand } from "./commands.js";

let page = null;
let prompting = false; // the teleprompter is on
let take = null; // while recording: { scene, sections, start, recorder, stream, chunks, startedAt, firstAt }

const elements = {
  prompter: document.getElementById("prompter"),
  toggle: document.getElementById("prompter-button"),
  countdown: document.getElementById("countdown"),
  record: document.getElementById("record"),
};

export function initRecording(shared) {
  page = shared;
  prompting = page.loadFlag("manimx.prompter");
  elements.toggle.setAttribute("aria-pressed", String(prompting));
  defineCommand({ id: "view.teleprompter", label: "Teleprompter", keys: ["T"], run: () => setPrompting(!prompting), checked: () => prompting });
  bindButton(elements.toggle, "view.teleprompter");
  defineCommand({ id: "record.cancel", label: "Cancel the take", keys: ["Escape"], run: () => cancelTake(), enabled: () => take !== null });
}

export const recordingTake = () => take !== null;

function setPrompting(on) {
  prompting = on;
  elements.toggle.setAttribute("aria-pressed", String(on));
  page.saveFlag("manimx.prompter", on);
  drawPrompter(page.state.time);
}

// -- the teleprompter -----------------------------------------------------------------

/** The words that count of section `section`, with their global times in the clip shown at `clip`. */
export function sectionWords(clip, section) {
  const words = section.counts === "audio" && section.audio ? section.audio.map((heard, index) => heard ?? section.script[index]) : section.script;
  return words.map((word, index) => ({ ...word, index, at: clip.start + section.start + word.start, sentence: section.sentences[index] }));
}

/** Every sentence of the scripts of the clips on the timeline: its words' global times. */
function sentences() {
  const { clips = [], scripts = {} } = page.state.timeline ?? {};
  const result = [];
  for (const clip of clips) {
    const script = scripts[clip.entry?.scene];
    if (!script) continue;
    for (const section of script.sections) {
      for (const word of sectionWords(clip, section)) {
        if (clip.end !== null && (word.at < clip.start - 1e-6 || word.at > clip.end + 1e-6)) continue;
        const last = result[result.length - 1];
        const key = `${section.id}:${word.sentence}`;
        if (last && last.clip === clip && last.key === key) last.words.push(word);
        else result.push({ clip, key, words: [word] });
      }
    }
  }
  return result.sort((a, b) => a.words[0].at - b.words[0].at);
}

/** Called by app.js whenever the playhead moves. */
export function drawPrompter(time) {
  if (take) followTake(time);
  const on = prompting || take !== null;
  const lead = page.state.timeline?.voice?.lead ?? 1.5;
  const all = on ? sentences() : [];
  // The sentence shown: the last one whose lead time has come, while it is not long over.
  let index = -1;
  all.forEach((sentence, i) => {
    if (sentence.words[0].at - lead <= time) index = i;
  });
  const current = all[index];
  const over = current && time > current.words[current.words.length - 1].at + 2.5; // said, and a moment more
  elements.prompter.hidden = !current || over;
  if (!current || over) return;
  elements.prompter.replaceChildren(line(current, time, "now"));
  if (all[index + 1]) elements.prompter.append(line(all[index + 1], time, "next"));
}

function line(sentence, time, kind) {
  const element = document.createElement("p");
  element.className = `prompt ${kind}`;
  for (const word of sentence.words) {
    const span = document.createElement("span");
    span.textContent = `${word.text} `;
    if (kind === "now") span.className = word.at <= time ? "said" : "";
    element.append(span);
  }
  return element;
}

// -- recording sections -------------------------------------------------------------------

/** Record sections `ids` of scene `scene`'s script in one go, as placed in clip `clipIndex`. */
export async function recordSections(clipIndex, scene, ids) {
  if (take) return;
  const clip = page.state.timeline.clips[clipIndex];
  const script = page.state.timeline.scripts?.[scene];
  const chosen = script?.sections.filter((section) => ids.includes(section.id)) ?? [];
  if (!clip || !chosen.length) return;
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false } });
  } catch (error) {
    say(`No microphone: ${error.message}`, true);
    return;
  }
  const recorder = new MediaRecorder(stream);
  const chunks = [];
  recorder.addEventListener("dataavailable", (event) => chunks.push(event.data));
  const started = new Promise((resolve) => recorder.addEventListener("start", resolve, { once: true }));
  recorder.start();
  await started;
  const start = clip.start + Math.min(...chosen.map((section) => section.start));
  take = { scene, sections: chosen.map((section) => section.id), start, recorder, stream, chunks, startedAt: performance.now(), firstAt: null };
  document.body.classList.add("recording-take");
  elements.record.setAttribute("aria-pressed", "true");
  const countdown = page.state.timeline.voice?.countdown ?? 3;
  page.seek(Math.max(0, start - countdown));
  say(`Recording ${chosen.length === 1 ? "a section" : `${chosen.length} sections`} of ${scene}: speak when the countdown ends. ● stops, Escape throws it away.`);
  page.play();
}

/** While recording: the countdown, and when the first section starts. */
function followTake(time) {
  const left = take.start - time;
  elements.countdown.hidden = left <= 0 || !page.state.playing;
  if (left > 0) elements.countdown.textContent = String(Math.ceil(left));
  else if (take.firstAt === null) take.firstAt = performance.now(); // the sections start now: in the take, this far in
}

async function finishTake() {
  const { recorder, stream, chunks } = take;
  const stopped = new Promise((resolve) => recorder.addEventListener("stop", resolve, { once: true }));
  recorder.stop();
  page.pause();
  await stopped;
  for (const track of stream.getTracks()) track.stop();
  document.body.classList.remove("recording-take");
  elements.countdown.hidden = true;
  elements.record.setAttribute("aria-pressed", "false");
  return new Blob(chunks, { type: recorder.mimeType });
}

/** Stop recording and use the take. */
export async function stopTake() {
  const { scene, sections, startedAt, firstAt, recorder } = take;
  const blob = await finishTake();
  take = null;
  if (firstAt === null) {
    say("The sections never started: nothing was kept.", true);
    return;
  }
  const suffix = recorder.mimeType.includes("ogg") ? "ogg" : recorder.mimeType.includes("mp4") ? "m4a" : "webm";
  const file = await uploadSound(blob, `${scene}-take.${suffix}`);
  if (!file) return;
  say("Listening to the take (Whisper)… the first time, it downloads its model.");
  const offset = Math.round(firstAt - startedAt) / 1000;
  const answer = await fetch("/api/script/take", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ scene, sections, file, offset }),
  }).then((response) => response.json());
  if (answer.error) {
    say(answer.error, true);
    return;
  }
  page.setVersion(answer.picture);
  say(answer.problem ? `Recorded; ${answer.problem}` : "Recorded: the words are found in your voice and count now. Ctrl+Z puts the plan back.", Boolean(answer.problem));
}

async function cancelTake() {
  await finishTake();
  take = null;
  say("Recording thrown away.");
}
