// A scene's voice-over on the timeline (ADR-0004), under its track: the
// script of each clip's scene, placed from the clip's start.
//
//   script   its sections, each a group with its script words in it
//   audio    the words found in a recording (only once there are some),
//            with a thin line to the script word each one is, showing how
//            far the recording strays from the plan
//   takes    the recordings, each whole under the sections it holds
//
// A section's words that count (script or audio, chosen per section) are
// drawn solid, the others faint. Dragging moves only what is drawn; the
// edit is sent once, on release (ADR-0004):
//
// * a section's top strip (or any space between its words) moves it, its words with it (a section of a take
//   moves its take and every section of it); its right edge resizes it,
//   never past its last word;
// * a word moves inside its section (a word past the end grows it), its
//   right edge sets its length; words keep their order;
// * drags snap to words, events, clip edges and the playhead (Shift:
//   freely);
// * double-click a section plays it, double-click again loops it;
// * click selects a section (Shift or Ctrl adds), for "record in one go"
//   and "equal gaps";
// * right-click shows what can be done (contextmenu.js).

import { showMenu } from "./contextmenu.js";
import { post, say, showSnap, snapTo } from "./editing.js";
import { openScript } from "./scriptview.js";
import { recordSections, sectionWords } from "./recording.js";

const SNAP_PIXELS = 8;
const selected = new Set(); // "scene\nsection id"
const waveforms = new Map(); // request URL: peaks
let page = null;
let playing = null; // { start, end, loop, started } while a section plays

export function initVoice(shared) {
  page = shared;
  // A section played: stop at its end, or start it over (looping).
  const watch = () => {
    if (playing && page.state.playing) {
      playing.started = true;
      if (page.state.time >= playing.end) {
        if (playing.loop) {
          page.seek(playing.start); // seeking pauses: play on from the start
          playing.started = false;
          page.play();
        }
        else {
          page.pause();
          playing = null;
        }
      }
    } else if (playing?.started && !page.state.playing) playing = null; // paused by hand (not: not started yet)
    requestAnimationFrame(watch);
  };
  requestAnimationFrame(watch);
}

/** Called by app.js under each scene track: the voice-over rows of its clips with scripts. */
export function drawVoice(onTrack, layer) {
  const scripts = page.state.timeline.scripts ?? {};
  const voiced = onTrack.filter(({ clip }) => scripts[clip.entry?.scene]);
  if (!voiced.length) return;
  const editable = page.state.timeline.editable;
  const scriptRow = page.addRow(`voice:${layer}`, 1, "script", "voice-row script-words", false);
  scriptRow.row.title = "The scripts of this track's scenes: a section per line. Drag to move, its right edge to resize; right-click for more";
  const heard = voiced.some(({ clip }) => scripts[clip.entry.scene].sections.some((section) => section.audio));
  const audioRow = heard ? page.addRow(`voice-audio:${layer}`, 1, "audio words", "voice-row audio-words", false) : null;
  if (audioRow) audioRow.row.title = "The words as found in the recordings; the thin lines show how far each is from its script word";
  const recorded = voiced.some(({ clip }) => scripts[clip.entry.scene].takes.length);
  const takeRow = recorded ? page.addRow(`takes:${layer}`, 1, "takes", "voice-row takes", false) : null;
  for (const { clip, index } of voiced) {
    const script = scripts[clip.entry.scene];
    for (const section of script.sections) {
      scriptRow.lane.append(sectionBox(clip, index, script, section, "script", editable));
      if (audioRow && section.audio) {
        audioRow.lane.append(sectionBox(clip, index, script, section, "audio", editable));
        for (const line of deviations(clip, section)) audioRow.lane.append(line);
      }
    }
    if (takeRow) for (const take of script.takes) takeRow.lane.append(takeBar(clip, index, script, take, editable));
  }
}

// -- sections and words ------------------------------------------------------------------

function sectionBox(clip, clipIndex, script, section, track, editable) {
  const box = document.createElement("div");
  const counts = section.counts === track || (track === "script" && !section.audio);
  box.className = `section ${track}${counts ? " counts" : ""}${section.take ? " recorded" : ""}`;
  box.dataset.scene = script.scene;
  box.dataset.section = section.id;
  box.dataset.clip = clipIndex;
  place(box, clip.start + section.start, section.length);
  box.classList.toggle("selected", selected.has(key(script.scene, section.id)));
  box.title = `${section.id}: ${section.text}\n${section.length.toFixed(2)} s · ${section.take ? "recorded" : "not recorded"} · ${section.counts} words count`;
  const words = track === "script" ? section.script : section.audio;
  words.forEach((word, index) => {
    if (!word) return; // not found in the recording
    const block = document.createElement("div");
    block.className = "word";
    block.dataset.index = index;
    block.textContent = word.text;
    block.title = `${word.text} at ${(clip.start + section.start + word.start).toFixed(2)} s, ${word.length.toFixed(2)} s long`;
    placeIn(block, word, section.length);
    if (editable) {
      const edge = document.createElement("div");
      edge.className = "word-end";
      edge.title = "Drag to make the word longer or shorter";
      edge.addEventListener("pointerdown", (event) => dragWord(event, block, clip, script, section, track, index, "length"));
      block.append(edge);
      block.addEventListener("pointerdown", (event) => dragWord(event, block, clip, script, section, track, index, "move"));
      block.addEventListener("contextmenu", (event) => wordMenu(event, clipIndex, script, section, index));
    }
    box.append(block);
  });
  if (editable) {
    const end = document.createElement("div");
    end.className = "section-end";
    end.title = "Drag to make the section longer or shorter (its words stay)";
    end.addEventListener("pointerdown", (event) => dragSection(event, box, clip, script, section, "length"));
    box.append(end);
    box.addEventListener("pointerdown", (event) => {
      if (event.target === box) dragSection(event, box, clip, script, section, "move");
    });
    box.addEventListener("dblclick", () => playSection(clip, section));
    box.addEventListener("contextmenu", (event) => sectionMenu(event, clipIndex, script, section));
  }
  return box;
}

/** Thin lines from each script word's start to its audio word's start. */
function deviations(clip, section) {
  const lines = [];
  section.audio.forEach((heard, index) => {
    const planned = section.script[index];
    if (!heard || !planned || Math.abs(heard.start - planned.start) < 0.01) return;
    const from = clip.start + section.start + Math.min(heard.start, planned.start);
    const line = document.createElement("div");
    line.className = "deviation";
    place(line, from, Math.abs(heard.start - planned.start));
    const shift = heard.start - planned.start;
    line.title = `${heard.text}: said ${Math.abs(shift).toFixed(2)} s ${shift > 0 ? "later" : "earlier"} than planned`;
    lines.push(line);
  });
  return lines;
}

function place(element, start, length) {
  element.style.left = `${page.percent(start)}%`;
  element.style.width = `${page.percent(Math.max(length, 0.01))}%`;
}

/** A word inside its section's box: in percent of the section's length. */
function placeIn(block, word, length) {
  block.style.left = `${(100 * word.start) / length}%`;
  block.style.width = `${(100 * Math.max(word.length, 0.02)) / length}%`;
}

const key = (scene, id) => `${scene}\n${id}`;

function select(event, script, section) {
  const id = key(script.scene, section.id);
  if (event.shiftKey || event.ctrlKey || event.metaKey) {
    if (selected.has(id)) selected.delete(id);
    else selected.add(id);
  } else if (!selected.has(id)) {
    selected.clear();
    selected.add(id);
  }
  for (const box of document.querySelectorAll(".section")) box.classList.toggle("selected", selected.has(key(box.dataset.scene, box.dataset.section)));
}

/** The selected sections of `scene` (at least `section`). */
function chosen(scene, section) {
  const ids = [...selected].filter((id) => id.startsWith(`${scene}\n`)).map((id) => id.split("\n")[1]);
  return ids.includes(section.id) ? ids : [section.id];
}

/** Where drags snap: words and sections of every script, events, clip edges, the playhead. */
function targets(skip) {
  const { clips, scripts = {} } = page.state.timeline;
  const times = [0, page.state.time];
  for (const clip of clips) {
    if (clip.end !== null) times.push(clip.start, clip.end);
    for (const retime of clip.retimes ?? []) if (retime.time !== null) times.push(retime.time);
    for (const wait of clip.waits ?? []) if (wait.time !== null) times.push(wait.time);
    const script = scripts[clip.entry?.scene];
    for (const section of script?.sections ?? []) {
      if (section.id === skip) continue;
      times.push(clip.start + section.start, clip.start + section.start + section.length);
      for (const word of sectionWords(clip, section)) times.push(word.at);
    }
  }
  return times;
}

function dragSection(event, box, clip, script, section, what) {
  event.stopPropagation();
  if (event.button !== 0) return;
  select(event, script, section);
  box.setPointerCapture(event.pointerId);
  const secondsPerPixel = page.state.span / page.elements.ruler.getBoundingClientRect().width;
  // A section of a take moves its take and every section of it.
  const take = section.take ? script.takes.find((item) => item.id === section.take) : null;
  const members = what === "move" && take ? take.sections : [section.id];
  const boxes = [...document.querySelectorAll(`.section[data-scene="${CSS.escape(script.scene)}"]`)].filter((other) => members.includes(other.dataset.section));
  const bars = take ? [...document.querySelectorAll(`.take[data-scene="${CSS.escape(script.scene)}"][data-take="${take.id}"]`)] : [];
  const lastWord = Math.max(0, ...section.script.map((word) => word.start + word.length), ...(section.audio ?? []).filter(Boolean).map((word) => word.start + word.length));
  const snapping = targets(section.id);
  let delta = 0;
  let moved = false;
  page.state.dragging = true;
  const onMove = (move) => {
    moved ||= Math.abs(move.clientX - event.clientX) > 2;
    if (!moved) return;
    delta = (move.clientX - event.clientX) * secondsPerPixel;
    const edges = what === "move" ? [clip.start + section.start, clip.start + section.start + section.length] : [clip.start + section.start + section.length];
    const snap = move.shiftKey ? null : snapTo(delta, edges, snapping, SNAP_PIXELS * secondsPerPixel);
    if (snap) delta += snap.shift;
    showSnap(snap ? snap.target : null);
    if (what === "move") {
      delta = Math.max(delta, -Math.min(...members.map((id) => script.sections.find((other) => other.id === id).start)));
      for (const other of [...boxes, ...bars]) other.style.transform = `translateX(${delta / secondsPerPixel}px)`;
    } else {
      delta = Math.max(delta, lastWord - section.length);
      for (const other of boxes) place(other, clip.start + section.start, section.length + delta);
    }
  };
  const onUp = async () => {
    box.removeEventListener("pointermove", onMove);
    box.removeEventListener("pointerup", onUp);
    showSnap(null);
    page.state.dragging = false;
    if (!moved) return;
    const round = (value) => Math.round(value * 1000) / 1000;
    const body = what === "move"
      ? { change: "move_section", section: section.id, start: round(Math.max(0, section.start + delta)) }
      : { change: "resize_section", section: section.id, length: round(section.length + delta) };
    if (!(await post("/api/script/change", { scene: script.scene, ...body }))) page.redraw();
  };
  box.addEventListener("pointermove", onMove);
  box.addEventListener("pointerup", onUp);
}

function dragWord(event, block, clip, script, section, track, index, what) {
  event.stopPropagation();
  if (event.button !== 0) return;
  const target = what === "length" ? event.currentTarget : block;
  target.setPointerCapture(event.pointerId);
  const words = track === "script" ? section.script : section.audio;
  const word = words[index];
  const box = block.parentElement;
  const secondsPerPixel = page.state.span / page.elements.ruler.getBoundingClientRect().width;
  // Words keep their order: a word passing its neighbour would run the scene's retimes on them backwards.
  const before = words.slice(0, index).findLast(Boolean);
  const after = words.slice(index + 1).find(Boolean);
  const lowest = (before ? before.start + 0.01 : 0) - word.start;
  const highest = after ? after.start - 0.01 - word.start : Infinity;
  const snapping = targets(null);
  const origin = clip.start + section.start;
  let delta = 0;
  let moved = false;
  page.state.dragging = true;
  const onMove = (move) => {
    moved ||= Math.abs(move.clientX - event.clientX) > 2;
    if (!moved) return;
    delta = (move.clientX - event.clientX) * secondsPerPixel;
    if (what === "move") {
      const snap = move.shiftKey ? null : snapTo(delta, [origin + word.start], snapping, SNAP_PIXELS * secondsPerPixel);
      if (snap) delta += snap.shift;
      showSnap(snap ? snap.target : null);
      delta = Math.min(highest, Math.max(lowest, delta));
      const length = Math.max(section.length, word.start + delta + word.length);
      if (length > section.length) place(box, origin, length); // past the end: the section grows
      placeIn(block, { start: word.start + delta, length: word.length }, length);
    } else {
      delta = Math.max(0.02 - word.length, delta);
      const length = Math.max(section.length, word.start + word.length + delta);
      if (length > section.length) place(box, origin, length);
      placeIn(block, { start: word.start, length: word.length + delta }, length);
    }
    page.showTime(origin + word.start + (what === "move" ? delta : 0));
  };
  const onUp = async () => {
    target.removeEventListener("pointermove", onMove);
    target.removeEventListener("pointerup", onUp);
    showSnap(null);
    page.state.dragging = false;
    if (!moved) return;
    const round = (value) => Math.round(value * 1000) / 1000;
    const moving = what === "move" ? { index, start: round(word.start + delta), length: word.length } : { index, start: word.start, length: round(word.length + delta) };
    if (!(await post("/api/script/change", { scene: script.scene, change: "move_words", section: section.id, track, words: [moving] }))) page.redraw();
  };
  target.addEventListener("pointermove", onMove);
  target.addEventListener("pointerup", onUp);
}

/** Play `section` alone; while it plays, a second double-click loops it. */
function playSection(clip, section) {
  const start = clip.start + section.start;
  if (playing && playing.start === start) {
    playing.loop = !playing.loop;
    say(playing.loop ? "Looping the section: double-click again or pause to stop." : "Playing the section to its end.");
    return;
  }
  playing = { start, end: start + section.length, loop: false };
  page.seek(start);
  page.play();
}

// -- takes ---------------------------------------------------------------------------------

function takeBar(clip, clipIndex, script, take, editable) {
  const bar = document.createElement("div");
  bar.className = "take";
  bar.dataset.scene = script.scene;
  bar.dataset.take = take.id;
  const members = script.sections.filter((section) => take.sections.includes(section.id));
  const end = Math.max(...members.map((section) => section.start + section.length));
  const from = Math.max(0, take.start);
  place(bar, clip.start + from, end - from);
  bar.title = `${take.file}: ${members.length} section${members.length === 1 ? "" : "s"} recorded in one go (right-click for more)`;
  const canvas = document.createElement("canvas");
  canvas.className = "waveform";
  bar.append(canvas);
  const name = document.createElement("span");
  name.className = "clip-name";
  name.textContent = take.file.split("/").pop();
  bar.append(name);
  drawWaveform(canvas, take.file, take.offset + (from - take.start), take.offset + (end - take.start), (page.percent(end - from) / 100) * page.elements.ruler.offsetWidth);
  if (editable) bar.addEventListener("contextmenu", (event) => takeMenu(event, clipIndex, script, take));
  return bar;
}

async function drawWaveform(canvas, file, from, to, pixels) {
  const buckets = Math.max(1, Math.min(4000, Math.round(pixels / 2)));
  const url = `/api/waveform?file=${encodeURIComponent(file)}&from=${from}&to=${to}&n=${buckets}`;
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
  peaks.forEach(([low, high], x) => context.fillRect(x, 32 - high * 32, 1, Math.max(1, (high - low) * 32)));
}

// -- right-click menus ------------------------------------------------------------------

const change = (scene, name, extra) => post("/api/script/change", { scene, change: name, ...extra });

function sectionMenu(event, clipIndex, script, section) {
  if (!selected.has(key(script.scene, section.id))) select({}, script, section);
  const ids = chosen(script.scene, section);
  const clip = page.state.timeline.clips[clipIndex];
  showMenu(event, [
    { label: ids.length > 1 ? `Record these ${ids.length} sections in one go` : "Record this section", action: () => recordSections(clipIndex, script.scene, ids) },
    { label: "Play it", action: () => playSection(clip, section) },
    { label: "Loop it", action: () => { playSection(clip, section); playing.loop = true; } },
    null,
    { label: "Use the script words", disabled: section.counts === "script", action: () => change(script.scene, "choose", { section: section.id, track: "script" }) },
    { label: "Use the audio words", disabled: !section.audio || section.counts === "audio", hint: section.audio ? "" : "Record it first", action: () => change(script.scene, "choose", { section: section.id, track: "audio" }) },
    { label: "Spread its script words evenly", action: () => change(script.scene, "spread_words", { section: section.id }) },
    { label: "Make it as long as its words", action: () => change(script.scene, "fit_length", { section: section.id }) },
    {
      label: ids.length < 2 ? "Make the gaps equal (select several first)" : `Make the gaps equal between these ${ids.length} sections`,
      disabled: ids.length < 2,
      hint: "Select several sections (Shift+click) first",
      action: () => {
        const gap = Number(prompt("Seconds between the sections:", "0.4"));
        if (Number.isFinite(gap) && gap >= 0) change(script.scene, "equal_gaps", { sections: ids, gap });
      },
    },
    null,
    { label: "Edit the text…", action: () => openScript(script.scene) },
  ]);
}

function wordMenu(event, clipIndex, script, section, index) {
  const clip = page.state.timeline.clips[clipIndex];
  const word = section.script[index];
  const events = [...new Set([...(clip.retimes ?? []).map((retime) => retime.name), ...(clip.waits ?? []).map((wait) => wait.event)])];
  const coupled = Object.entries(clip.couplings ?? {}).filter(([, how]) => how.word?.[0] === section.id && how.word?.[1] === index && how.by === "hand").map(([name]) => name);
  showMenu(event, [
    {
      label: `Couple an event of ${clip.name} to "${word.text}"…`,
      disabled: !events.length,
      hint: events.length ? "" : "The scene has no retime or wait_for",
      action: () => {
        const name = prompt(`Which event follows "${word.text}"?\n${events.join(", ")}`, events[0]);
        if (name && events.includes(name)) setEvent(clipIndex, name, { word: [section.id, index] });
      },
    },
    ...coupled.map((name) => ({ label: `Uncouple ${name}`, action: () => setEvent(clipIndex, name, null) })),
    null,
    {
      label: "Length to the next word",
      action: () => {
        const next = section.script[index + 1];
        const length = Math.max(0.02, (next ? next.start : section.length) - word.start);
        change(script.scene, "move_words", { section: section.id, track: "script", words: [{ index, start: word.start, length: Math.round(length * 1000) / 1000 }] });
      },
    },
  ]);
}

function takeMenu(event, clipIndex, script, take) {
  showMenu(event, [
    {
      label: "Find the word times again (Whisper)",
      hint: "Listen to the recording again: new audio words, and so new subtitles",
      action: async () => {
        say("Listening to the take again (Whisper)…");
        const answer = await fetch("/api/script/find", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ scene: script.scene, take: take.id }) }).then((response) => response.json());
        if (answer.error) say(answer.error, true);
        else {
          page.setVersion(answer.picture);
          say(answer.problem ?? "The words are found again. Ctrl+Z undoes it.", Boolean(answer.problem));
        }
      },
    },
    { label: "Record its sections again", action: () => recordSections(clipIndex, script.scene, [...take.sections]) },
    null,
    { label: "Remove the take (its sections stay)", action: () => change(script.scene, "remove_take", { take: take.id }) },
  ]);
}

/** Clip `clipIndex`'s event `name`: coupled to a word, fixed ({time}), or by name again (null). */
export function setEvent(clipIndex, name, how) {
  const clip = page.state.timeline.clips[clipIndex];
  const events = { ...(clip.entry?.events ?? {}) };
  if (how === null) delete events[name];
  else events[name] = how;
  return post("/api/clip", { index: clipIndex, events });
}
