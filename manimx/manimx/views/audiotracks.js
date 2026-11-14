// Audio tracks: sound files on the timeline, outside any scene (a
// voice-over, music, a recording), below the scenes' tracks.
//
// Drop sound files from the desktop onto an audio track (or "New audio
// track") to put them there at the drop time: each is uploaded into the
// project's assets/audio/ (POST /api/asset) and placed (/api/audio/add).
// Record (the microphone button) plays the timeline from the playhead
// and records the microphone meanwhile, so a voice-over is spoken to the
// picture; stopping puts the recording on the first audio track free for
// it, where the recording started.
//
// An audio clip's bar shows its waveform (/api/waveform, the peaks of the
// part it plays). Like scene clips: click selects (Shift or Ctrl adds),
// drag moves it (up or down to another audio track), its ends cut it,
// drags snap (Alt: freely), Delete removes, every edit is undone with
// Ctrl+Z. The inspector shows the selected audio clip's start and volume.
//
// Script parts (bin.js) are dropped onto script tracks. Before a part is
// recorded its bar is dashed and silent, its words timed as if read out.
// A part's clip moves only as a whole, words and all: its words are
// timed in a row of their own under the track, opened with the clip's
// arrow, where dragging a word times it by hand (Shift: its sentence;
// scenes synced to it follow at once). The inspector times a recorded
// part's words again with Whisper. A locked track's clips do not move.

import { PART_TYPE, SOUND_TYPE, scriptPart } from "./bin.js";
import { button, field, liveSender, liveSlider, numberInput, onFrame, paragraph, post, say, showSnap, snapTo, timeAtUnclamped } from "./editing.js";
import { isLocked, trackHead } from "./trackheads.js";
import { recordPart, recordingPart, stopTake } from "./recording.js";

const SNAP_PIXELS = 8;
const selected = new Set(); // indices of the selected audio clips
const waveforms = new Map(); // request URL: peaks
let page = null;
let recording = null; // { recorder, start, chunks } while recording

const panel = document.getElementById("audio-editor");
const recordButton = document.getElementById("record");

export function initAudio(shared) {
  page = shared;
  recordButton.addEventListener("click", record);
  document.addEventListener("keydown", (event) => {
    if (event.target.closest("input, select, textarea, dialog") || !page.state.timeline?.editable) return;
    if (event.key.toLowerCase() === "r" && !event.ctrlKey && !event.metaKey && !event.altKey) record();
  });
  document.addEventListener("manimx:scripts", () => {
    if (!page.state.dragging) page.redraw(); // the script parts' words arrived
  });
  document.addEventListener("manimx:select", (event) => {
    if (event.detail !== "audio" && selected.size) {
      selected.clear();
      markSelected();
      drawPanel();
    }
  });
  document.addEventListener("keydown", (event) => {
    if (event.target.closest("input, select, textarea, dialog") || !page.state.timeline?.editable) return;
    if ((event.key === "Delete" || event.key === "Backspace") && selected.size) {
      event.preventDefault();
      const indices = [...selected];
      selected.clear();
      post("/api/audio/remove", { indices });
    }
    if (event.key === "Escape" && selected.size) {
      selected.clear();
      markSelected();
      drawPanel();
    }
  });
}

/** The key that keeps a part's clip open (its words row shown). */
const partKey = (clip) => `part:${clip.script}:${clip.part}`;

/** Kind of track a clip is on: script parts on script tracks, sounds on audio tracks. */
const kindOf = (clip) => (clip.script ? "scripts" : "audio");

/** Called by app.js after the scenes' tracks: the script tracks, then the audio tracks. */
export function drawAudioTracks() {
  const { audio = [], editable } = page.state.timeline;
  for (const index of [...selected]) if (!audio[index]) selected.delete(index);
  recordButton.hidden = !editable;
  for (const kind of ["scripts", "audio"]) {
    const clips = audio.map((clip, index) => ({ clip, index })).filter(({ clip }) => kindOf(clip) === kind);
    if (!editable && !clips.length) continue;
    const named = Object.keys(page.state.timeline.tracks?.[kind] ?? {}).map(Number);
    const tracks = [...new Set([...clips.map(({ clip }) => clip.track), ...named])].sort((a, b) => a - b);
    const rowKind = kind === "scripts" ? "script-track" : "audio-track";
    for (const track of tracks) {
      const { row, lane } = page.addRow(`${kind}:${track}`, 0, "", `track ${rowKind}`, false);
      trackHead(row, kind, track);
      soundLane(lane, kind, track);
      const onTrack = clips.filter(({ clip }) => clip.track === track);
      for (const { clip, index } of onTrack) lane.append(audioBar(clip, index));
      const open = onTrack.filter(({ clip }) => clip.script && page.state.open.has(partKey(clip)));
      if (open.length) {
        const words = page.addRow(`words:${track}`, 1, "words", "words-row", false);
        words.row.title = "The words of the open parts above: drag one to time it, Shift+drag moves its sentence";
        for (const { clip } of open) wordBlocks(words.lane, clip);
      }
    }
    if (editable) {
      const free = tracks.length ? tracks[tracks.length - 1] + 1 : 0;
      const label = kind === "scripts" ? "New script track" : "New audio track";
      const { row, lane } = page.addRow(`${kind}:${free}`, 0, label, `track ${rowKind} new-track`, false);
      row.title = kind === "scripts" ? "Drag a script part here (from Scripts, left) to put it on a new script track" : "Drop a sound here to put it on a new audio track";
      soundLane(lane, kind, free);
    }
  }
  drawPanel();
}

// -- dropping and recording -------------------------------------------------------

/** A script track's or audio track's lane: script parts are dropped on
 * script tracks, sounds (from the bin or the desktop) on audio tracks. */
function soundLane(lane, kind, track) {
  lane.dataset.kind = kind;
  lane.dataset.track = track;
  if (!page.state.timeline.editable) return;
  const row = lane.parentElement;
  const types = kind === "scripts" ? [PART_TYPE] : ["Files", SOUND_TYPE];
  lane.addEventListener("dragover", (event) => {
    if (!types.some((type) => event.dataTransfer.types.includes(type))) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = "copy";
    row.classList.add("drop");
  });
  lane.addEventListener("dragleave", () => row.classList.remove("drop"));
  lane.addEventListener("drop", async (event) => {
    row.classList.remove("drop");
    const at = onFrame(timeAtUnclamped(event.clientX));
    const part = event.dataTransfer.getData(PART_TYPE);
    if (part) {
      event.preventDefault();
      const { script, part: index } = JSON.parse(part);
      const placed = scriptPart(script, index)?.clip;
      if (placed !== null && placed !== undefined) post("/api/audio/edit", { index: placed, start: at, track });
      else post("/api/audio/add", { script, part: index, start: at, track });
      return;
    }
    const sound = event.dataTransfer.getData(SOUND_TYPE);
    if (sound) {
      event.preventDefault();
      post("/api/audio/add", { file: sound, start: at, track });
      return;
    }
    const files = [...event.dataTransfer.files];
    if (!files.length) return;
    event.preventDefault();
    let start = onFrame(timeAtUnclamped(event.clientX));
    for (const file of files) {
      const length = await placeFile(file, file.name, start, track);
      if (length === null) break;
      start = onFrame(start + length); // several files: one after the other
    }
  });
  lane.addEventListener("pointerdown", (event) => {
    if (event.target !== lane) return;
    if (selected.size) {
      selected.clear();
      markSelected();
      drawPanel();
    }
  });
}

/** Upload `blob` as `name` and put it on `track` at `start`; its length in seconds, or null if that failed. */
async function placeFile(blob, name, start, track) {
  say(`Uploading ${name}…`);
  try {
    const response = await fetch(`/api/asset?name=${encodeURIComponent(name)}`, { method: "POST", body: blob });
    const answer = await response.json();
    if (!response.ok) throw new Error(answer.error);
    if (!(await post("/api/audio/add", { file: answer.file, start, track }))) return null;
    const timeline = await (await fetch("/api/timeline")).json();
    const added = timeline.audio.findLast((clip) => clip.file === answer.file);
    return added ? added.end - added.start : 0;
  } catch (error) {
    say(`${name}: ${error.message}`, true);
    return null;
  }
}

/** ●: record the selected script part (with a countdown and the
 * teleprompter), or with nothing selected a free voice-over from the
 * playhead; pressed again, stop. */
async function record() {
  if (recordingPart()) {
    recordButton.setAttribute("aria-pressed", "false");
    await stopTake();
    return;
  }
  if (recording) {
    stopRecording();
    return;
  }
  const { audio } = page.state.timeline;
  const part = [...selected].find((index) => audio[index]?.script);
  if (part !== undefined) {
    recordButton.setAttribute("aria-pressed", "true");
    await recordPart(part);
    if (!recordingPart()) recordButton.setAttribute("aria-pressed", "false"); // no microphone
    return;
  }
  startRecording();
}

async function startRecording() {
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false } });
  } catch (error) {
    say(`No microphone: ${error.message}`, true);
    return;
  }
  const recorder = new MediaRecorder(stream);
  recording = { recorder, start: page.state.time, chunks: [] };
  recorder.addEventListener("dataavailable", (event) => recording?.chunks.push(event.data));
  recorder.start();
  recordButton.setAttribute("aria-pressed", "true");
  say("Recording: speak to the picture; press the record button again to stop.");
  page.play();
}

async function stopRecording() {
  const { recorder, start, chunks } = recording;
  const stopped = new Promise((resolve) => recorder.addEventListener("stop", resolve, { once: true }));
  recorder.stop();
  page.pause();
  await stopped;
  for (const track of recorder.stream.getTracks()) track.stop();
  recording = null;
  recordButton.setAttribute("aria-pressed", "false");
  const blob = new Blob(chunks, { type: recorder.mimeType });
  const suffix = recorder.mimeType.includes("ogg") ? "ogg" : recorder.mimeType.includes("mp4") ? "m4a" : "webm";
  // The first audio track with room for it from where it started (its length is not known before it is decoded).
  const audio = page.state.timeline.audio ?? [];
  const tracks = [...new Set(audio.map((clip) => clip.track))].sort((a, b) => a - b);
  const track = tracks.find((t) => !audio.some((clip) => clip.track === t && clip.end > start)) ?? (tracks.length ? tracks[tracks.length - 1] + 1 : 0);
  await placeFile(blob, `recording.${suffix}`, onFrame(start), track);
}

// -- bars: waveform, selecting, dragging -------------------------------------------------

function audioBar(clip, index) {
  const bar = document.createElement("div");
  bar.className = `clip-body audio-body${clip.recorded ? "" : " planned"}`;
  bar.dataset.audio = index;
  bar.style.left = `${page.percent(clip.start)}%`;
  bar.style.width = `${page.percent(clip.end - clip.start)}%`;
  const what = clip.script ? `Part ${clip.part + 1} of the script ${clip.script}${clip.recorded ? "" : ", not recorded yet"}` : clip.file;
  bar.title = `${what}: ${clip.start.toFixed(2)} – ${clip.end.toFixed(2)} s`;
  bar.classList.toggle("selected", selected.has(index));
  const canvas = document.createElement("canvas");
  canvas.className = "waveform";
  bar.append(canvas);
  if (clip.script) {
    const expand = document.createElement("button");
    expand.type = "button";
    expand.className = "expand";
    expand.setAttribute("aria-expanded", String(page.state.open.has(partKey(clip))));
    expand.title = "Show its words below the track, to time them";
    expand.addEventListener("pointerdown", (event) => event.stopPropagation());
    expand.addEventListener("click", (event) => {
      event.stopPropagation();
      page.toggle(partKey(clip));
    });
    bar.append(expand);
  }
  const name = document.createElement("span");
  name.className = "clip-name";
  name.textContent = clip.name;
  bar.append(name);
  if (clip.recorded) drawWaveform(canvas, clip, index, (page.percent(clip.end - clip.start) / 100) * page.elements.ruler.offsetWidth);
  bar.append(...fades(clip));
  if (page.state.timeline.editable && !isLocked(kindOf(clip), clip.track)) {
    bar.classList.add("editable");
    for (const edge of ["in", "out"]) {
      const handle = document.createElement("div");
      handle.className = `handle ${edge}`;
      handle.title = edge === "in" ? "Drag to cut the start" : "Drag to cut the end";
      handle.addEventListener("pointerdown", (event) => startDrag(event, edge, index));
      bar.append(handle);
    }
    bar.addEventListener("pointerdown", (event) => startDrag(event, "move", index));
  }
  return bar;
}

/** A clip's fades: shaded ramps at its ends, each with a handle at the top to drag. */
function fades(clip) {
  const index = page.state.timeline.audio.indexOf(clip);
  const length = clip.end - clip.start;
  return ["fade_in", "fade_out"].map((key) => {
    const ramp = document.createElement("div");
    ramp.className = `fade ${key === "fade_in" ? "in" : "out"}`;
    const show = (seconds) => {
      ramp.style.width = `${(seconds / length) * 100}%`;
      ramp.title = `${key === "fade_in" ? "Fade in" : "Fade out"}: ${seconds.toFixed(2)} s (drag the corner)`;
    };
    show(clip[key]);
    const handle = document.createElement("div");
    handle.className = "fade-handle";
    handle.title = key === "fade_in" ? "Drag to fade in" : "Drag to fade out";
    ramp.append(handle);
    if (!page.state.timeline.editable || isLocked(kindOf(clip), clip.track)) return ramp;
    handle.addEventListener("pointerdown", (event) => {
      event.stopPropagation();
      selectOnly(index);
      handle.setPointerCapture(event.pointerId);
      const secondsPerPixel = page.state.span / page.elements.ruler.getBoundingClientRect().width;
      const send = liveSender("/api/audio/edit", () => {});
      page.state.dragging = true;
      const onMove = (move) => {
        const delta = (move.clientX - event.clientX) * secondsPerPixel * (key === "fade_in" ? 1 : -1);
        const seconds = Math.round(Math.min(length / 2, Math.max(0, clip[key] + delta)) * 100) / 100;
        show(seconds);
        send({ index, [key]: seconds });
      };
      const onUp = async () => {
        handle.removeEventListener("pointermove", onMove);
        handle.removeEventListener("pointerup", onUp);
        await send.idle();
        page.state.dragging = false;
      };
      handle.addEventListener("pointermove", onMove);
      handle.addEventListener("pointerup", onUp);
    });
    return ramp;
  });
}

/** The words a script part's clip plays, as blocks on `lane` (the words row under its track). */
function wordBlocks(lane, clip) {
  const part = scriptPart(clip.script, clip.part);
  if (!part) return;
  const cutIn = clip.cut?.[0] ?? 0;
  const length = clip.end - clip.start;
  const place = (block, word) => {
    block.style.left = `${page.percent(clip.start + word.start - cutIn)}%`;
    block.style.width = `${page.percent(Math.max(word.end - word.start, 0.02))}%`;
  };
  const editable = page.state.timeline.editable && !isLocked(kindOf(clip), clip.track);
  part.words.forEach((word, index) => {
    if (word.end < cutIn || word.start > cutIn + length) return;
    const block = document.createElement("div");
    block.className = "word";
    block.dataset.part = partKey(clip);
    block.dataset.index = index;
    block.textContent = word.text;
    block.title = `${word.text} at ${(clip.start + word.start - cutIn).toFixed(2)} s${editable ? ": drag to time it, Shift+drag moves its sentence" : ""}`;
    place(block, word);
    if (editable) block.addEventListener("pointerdown", (event) => dragWord(event, block, clip, index, word, place));
    lane.append(block);
  });
}

/** Drag a word in time, with Shift its whole sentence (the frame at the word shows meanwhile). */
function dragWord(event, block, clip, index, word, place) {
  event.stopPropagation();
  selectOnly(page.state.timeline.audio.indexOf(clip));
  block.setPointerCapture(event.pointerId);
  const cutIn = clip.cut?.[0] ?? 0;
  const secondsPerPixel = page.state.span / page.elements.ruler.getBoundingClientRect().width;
  const words = scriptPart(clip.script, clip.part).words;
  const indices = event.shiftKey ? words.map((other, i) => (other.sentence === word.sentence ? i : -1)).filter((i) => i >= 0) : [index];
  const blocks = new Map(indices.map((i) => [i, block.parentElement.querySelector(`.word[data-part="${CSS.escape(partKey(clip))}"][data-index="${i}"]`)]));
  // Words keep their order: a word passing its neighbour would make the
  // scenes' retimes on them run time backwards (those retimes would be skipped).
  const first = Math.min(...indices);
  const last = Math.max(...indices);
  const gap = 0.01;
  const lowest = (first > 0 ? words[first - 1].start + gap : 0) - words[first].start;
  const highest = last < words.length - 1 ? words[last + 1].start - gap - words[last].start : Infinity;
  let delta = 0;
  let moved = null;
  page.state.dragging = true;
  const round = (value) => Math.round(value * 1000) / 1000;
  // Only the blocks move while dragging; the edit is sent once, on release
  // (every step would retime the scenes retimed on these words).
  const onMove = (move) => {
    delta = Math.min(highest, Math.max(lowest, (move.clientX - event.clientX) * secondsPerPixel));
    moved = indices.map((i) => ({ index: i, start: round(words[i].start + delta), end: round(words[i].end + delta) }));
    for (const item of moved) if (blocks.get(item.index)) place(blocks.get(item.index), item);
  };
  const onUp = async () => {
    block.removeEventListener("pointermove", onMove);
    block.removeEventListener("pointerup", onUp);
    page.state.dragging = false;
    if (moved && (await post("/api/script/words", { script: clip.script, part: clip.part, words: moved }))) page.showTime(clip.start + word.start + delta - cutIn);
  };
  block.addEventListener("pointermove", onMove);
  block.addEventListener("pointerup", onUp);
}

async function drawWaveform(canvas, clip, index, pixels) {
  const buckets = Math.max(1, Math.min(4000, Math.round(pixels / 2)));
  const from = clip.offset + (clip.cut?.[0] ?? 0); // the file's seconds
  const to = clip.offset + (clip.cut?.[1] ?? clip.length);
  const url = `/api/waveform?index=${index}&from=${from}&to=${to}&n=${buckets}&file=${encodeURIComponent(clip.file)}`;
  let peaks = waveforms.get(url);
  if (!peaks) {
    try {
      const response = await fetch(url);
      if (!response.ok) return;
      peaks = await response.json();
      waveforms.set(url, peaks);
    } catch {
      return;
    }
  }
  canvas.width = buckets;
  canvas.height = 64;
  const context = canvas.getContext("2d");
  context.fillStyle = "rgb(120 220 160 / 0.8)";
  peaks.forEach(([low, high], x) => {
    const top = 32 - high * 32 * clip.volume;
    context.fillRect(x, top, 1, Math.max(1, (high - low) * 32 * clip.volume));
  });
}

/** Select audio clip `index` alone (a click on it, or on its words, volume line or fades). */
function selectOnly(index) {
  if (selected.size === 1 && selected.has(index)) return;
  selected.clear();
  selected.add(index);
  document.dispatchEvent(new CustomEvent("manimx:select", { detail: "audio" }));
  markSelected();
  drawPanel();
}

function markSelected() {
  for (const bar of document.querySelectorAll(".audio-body")) bar.classList.toggle("selected", selected.has(Number(bar.dataset.audio)));
}

/** The track of `kind` under the pointer, or null. */
function trackAt(kind, clientX, clientY) {
  const lane = document.elementFromPoint(clientX, clientY)?.closest(".row")?.querySelector(`.lane[data-kind="${kind}"]`);
  return lane ? Number(lane.dataset.track) : null;
}

/** Drag `edge` ("move", "in" or "out") of audio clip `index` (moving: every selected one). */
function startDrag(event, edge, index) {
  event.stopPropagation();
  const additive = event.shiftKey || event.ctrlKey || event.metaKey;
  if (additive) {
    if (selected.has(index)) selected.delete(index);
    else selected.add(index);
  } else if (!selected.has(index) || edge !== "move") {
    selected.clear();
    selected.add(index);
  }
  document.dispatchEvent(new CustomEvent("manimx:select", { detail: "audio" }));
  markSelected();
  drawPanel();
  if (additive) return;
  const { audio, clips } = page.state.timeline;
  const clip = audio[index];
  // Moving: every selected clip on the same kind of track (scripts move with scripts, sounds with sounds).
  const moving = edge === "move" ? [...selected].filter((i) => kindOf(audio[i]) === kindOf(audio[index])) : [index];
  const bars = new Map(moving.map((i) => [i, document.querySelector(`.audio-body[data-audio="${i}"]`)]));
  const start = new Map(moving.map((i) => [i, { left: parseFloat(bars.get(i).style.left), width: parseFloat(bars.get(i).style.width) }]));
  const secondsPerPixel = page.state.span / page.elements.ruler.getBoundingClientRect().width;
  const edges = edge === "move" ? moving.flatMap((i) => [audio[i].start, audio[i].end]) : [edge === "in" ? clip.start : clip.end];
  const targets = [
    0,
    page.state.time,
    ...clips.flatMap((other) => [other.start, other.end].filter((time) => time !== null)),
    ...audio.flatMap((other, i) => (moving.includes(i) ? [] : [other.start, other.end])),
  ];
  const grab = { delta: 0, tracks: 0, moved: false };
  const send = liveSender("/api/audio/edit", () => {
    if (edge !== "move") page.showTime(edge === "in" ? clip.start + grab.delta : clip.end + grab.delta);
  });
  page.state.dragging = true;
  const keep = (delta) => {
    const cutIn = clip.cut?.[0] ?? 0;
    const cutOut = clip.cut?.[1] ?? clip.length;
    if (edge === "move") return Math.max(delta, -Math.min(...moving.map((i) => audio[i].start)));
    if (edge === "in") return Math.min(Math.max(delta, -cutIn, -clip.start), cutOut - cutIn - 0.01);
    return Math.min(Math.max(delta, -(cutOut - cutIn - 0.01)), clip.length - cutOut);
  };
  const onMove = (move) => {
    grab.moved ||= Math.abs(move.clientX - event.clientX) > 2 || Math.abs(move.clientY - event.clientY) > 8;
    if (!grab.moved) return;
    let delta = keep(onFrame((move.clientX - event.clientX) * secondsPerPixel));
    const snap = move.altKey ? null : snapTo(delta, edges, targets, SNAP_PIXELS * secondsPerPixel);
    if (snap) delta = keep(delta + snap.shift);
    showSnap(snap ? snap.target : null);
    let tracks = grab.tracks;
    if (edge === "move") {
      const over = trackAt(kindOf(clip), move.clientX, move.clientY);
      if (over !== null) tracks = Math.max(over - clip.track, -Math.min(...moving.map((i) => audio[i].track)));
    }
    if (delta === grab.delta && tracks === grab.tracks) return;
    grab.delta = delta;
    grab.tracks = tracks;
    const shift = page.percent(delta);
    for (const i of moving) {
      const bar = bars.get(i);
      const { left, width } = start.get(i);
      if (edge !== "out") bar.style.left = `${left + shift}%`;
      if (edge === "in") bar.style.width = `${width - shift}%`;
      if (edge === "out") bar.style.width = `${width + shift}%`;
      const lane = document.querySelector(`.lane[data-kind="${kindOf(audio[i])}"][data-track="${audio[i].track + tracks}"]`);
      if (lane && bar.parentElement !== lane) lane.append(bar);
    }
    const round = (value) => Math.round(value * 1e6) / 1e6;
    send({
      clips: moving.map((i) => {
        const other = audio[i];
        if (edge === "move") return { index: i, start: round(other.start + delta), track: other.track + tracks };
        const cutIn = other.cut?.[0] ?? 0;
        const cutOut = other.cut?.[1] ?? other.length;
        const cut = edge === "in" ? [round(cutIn + delta), other.cut?.[1] ?? null] : [other.cut?.[0] ?? null, round(cutOut + delta)];
        if (cut[0] !== null && cut[0] <= 1e-9) cut[0] = null;
        if (cut[1] !== null && cut[1] >= other.length - 1e-9) cut[1] = null;
        return edge === "in" ? { index: i, start: round(other.start + delta), cut } : { index: i, cut };
      }),
    });
  };
  const onUp = async () => {
    removeEventListener("pointermove", onMove);
    removeEventListener("pointerup", onUp);
    showSnap(null);
    await send.idle();
    page.state.dragging = false;
    if (!grab.moved) page.redraw();
  };
  addEventListener("pointermove", onMove);
  addEventListener("pointerup", onUp);
}

// -- the inspector ------------------------------------------------------------------

function drawPanel() {
  panel.replaceChildren();
  if (!selected.size) return;
  const { audio } = page.state.timeline;
  const heading = document.createElement("h2");
  panel.append(heading);
  if (selected.size > 1) {
    heading.textContent = `${selected.size} sounds`;
    panel.append(paragraph("Drag one of them to move them all; Delete removes them."));
    return;
  }
  const index = [...selected][0];
  const clip = audio[index];
  const edit = (changes) => post("/api/audio/edit", { index, ...changes });
  const live = (key) => (value) => ({ index, [key]: value });
  heading.textContent = clip.script ? `${clip.script}, part ${clip.part + 1}` : clip.name;
  const what = clip.script
    ? clip.recorded
      ? "Recorded. Its words are moments scenes sync to; open the clip's arrow to time them by hand."
      : "Not recorded yet: silent, its words timed as if read out. Select it and press ● to record it."
    : clip.file;
  const longest = Math.max(0.1, Math.min(10, (clip.end - clip.start) / 2));
  const seconds = (value) => `${value.toFixed(1)} s`;
  const exact = document.createElement("details");
  const summary = document.createElement("summary");
  summary.textContent = "Exact place";
  exact.append(
    summary,
    field("Starts at", numberInput(clip.start, 0, null, 1 / page.state.timeline.fps, (value) => edit({ start: value })), "s"),
    field("Track", numberInput(clip.track + 1, 1, null, 1, (value) => edit({ track: Math.round(value) - 1 })), "", "Audio 1 is the first"),
  );
  panel.append(
    paragraph(what),
    field("Volume", liveSlider({ value: clip.volume, min: 0, max: 2, step: 0.01, format: (v) => `${Math.round(v * 100)} %`, route: "/api/audio/edit", body: live("volume"), reset: 1 }), "", "Of this sound; the track's slider sets the whole track"),
    field("Fade in", liveSlider({ value: Math.min(clip.fade_in, longest), min: 0, max: longest, step: 0.05, format: seconds, route: "/api/audio/edit", body: live("fade_in"), reset: 0 }), "", "Rises from silence at its start"),
    field("Fade out", liveSlider({ value: Math.min(clip.fade_out, longest), min: 0, max: longest, step: 0.05, format: seconds, route: "/api/audio/edit", body: live("fade_out"), reset: 0 }), "", "Falls to silence at its end"),
    exact,
    ...(clip.script && clip.recorded ? [retimeButton(clip)] : []),
    button("Remove from the timeline (Delete)", () => {
      selected.clear();
      post("/api/audio/remove", { indices: [index] });
    }),
  );
}

/** "Time the words again": Whisper listens to the part's take once more,
 * replacing the words' times (moved by hand or not); Ctrl+Z puts them back. */
function retimeButton(clip) {
  const element = button("Time the words again (Whisper)", async () => {
    element.disabled = true;
    say(`Listening to part ${clip.part + 1} of ${clip.script} again (Whisper)…`);
    try {
      const answer = await fetch("/api/script/take", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ script: clip.script, part: clip.part, file: clip.file, offset: clip.offset }),
      }).then((response) => response.json());
      if (answer.error) say(answer.error, true);
      else {
        page.setVersion(answer.picture);
        say(answer.problem ?? "Its words are timed to the recording again. Ctrl+Z undoes it.", Boolean(answer.problem));
      }
    } finally {
      element.disabled = false;
    }
  });
  element.title = "Let Whisper time this part's words to its recording again, replacing the times they have now";
  return element;
}
