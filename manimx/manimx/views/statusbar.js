// The status bar at the bottom: CPU, memory and what is being computed.
//
// Each second it asks /api/status (the Python side: its process's CPU and
// memory, a running render) and adds what the page itself knows: its own
// tasks (thumbnails, the sound mix: setTask), the JavaScript heap (Chrome
// only; in the page alone it holds Python's memory, so that is shown
// instead), Python's memory when Python runs in the page (host.js:
// setPageMemory), and how busy the page's thread is. In the page alone
// Python runs on that thread, so "page busy" is its CPU use there; the
// browser does not tell a page its process's CPU.

import { drawingGpu, gpuChoice, GPU_CHOICES, setGpuChoice } from "./drawing.js";

const tasks = new Map(); // name: text, from the page's own work
let pageMemory = null; // () => bytes of Python's memory, when it runs in the page
let busy = 0; // the page thread's late time in this second, ms
let element = null; // where the numbers go, redrawn each second
let gpuPicker = null; // which GPU the page draws on: kept, not redrawn

/** Show `text` for task `name` (empty: the task is done). */
export function setTask(name, text) {
  if (text) tasks.set(name, text);
  else tasks.delete(name);
  if (element) draw(last);
}

/** Where Python's memory is read when Python runs in the page (host.js). */
export function setPageMemory(read) {
  pageMemory = read;
}

let last = {};

export function startStatusBar() {
  const bar = document.getElementById("statusbar");
  if (!bar) return;
  element = document.createElement("span");
  element.className = "status-numbers";
  bar.append(element);
  // How busy the page's thread is: a 50 ms timer that fires late was
  // waited for by other work (https://developer.mozilla.org/docs/Web/API/Window/setTimeout#reasons_for_delays_longer_than_specified).
  let expected = performance.now() + 50;
  const tick = () => {
    const now = performance.now();
    busy += Math.max(0, now - expected);
    expected = now + 50;
    setTimeout(tick, 50);
  };
  setTimeout(tick, 50);
  const poll = async () => {
    let status = {};
    try {
      const response = await fetch("/api/status");
      if (response.ok) status = await response.json();
    } catch {
      // the server is restarting: show the page's part
    }
    status.busy = Math.min(100, busy / 10);
    if (drawingGpu && !gpuPicker) bar.append(makeGpuPicker());
    busy = 0;
    draw(status);
    setTimeout(poll, 1000);
  };
  poll();
}

function draw(status) {
  last = status;
  const parts = [];
  if (status.cpu !== null && status.cpu !== undefined) parts.push(["CPU", `${Math.round(status.cpu)} %`, "The editor's Python process, percent of one core"]);
  const python = status.memory ?? pageMemory?.();
  if (python) parts.push(["Python", megabytes(python), pageMemory ? "Python's memory in the page (Pyodide)" : "The editor's Python process, resident memory"]);
  const heap = performance.memory?.usedJSHeapSize;
  if (heap && !pageMemory) parts.push(["Page", megabytes(heap), "The page's JavaScript memory"]);
  if (status.busy !== undefined) parts.push(["Busy", `${Math.round(status.busy)} %`, "How much of the last second the page's thread was working (in the page alone: Python too)"]);
  const work = [...tasks.values(), ...(status.tasks ?? []).map((task) => (task.total ? `${task.name} ${task.done ?? 0}/${task.total}` : task.name))];
  element.replaceChildren(
    ...parts.map(([label, value, hint]) => {
      const item = document.createElement("span");
      item.title = hint;
      item.innerHTML = `<b></b> `;
      item.firstChild.textContent = label;
      item.append(value);
      return item;
    }),
    Object.assign(document.createElement("span"), { className: "status-work", textContent: work.length ? work.join(" · ") : "Idle" }),
  );
}

function megabytes(bytes) {
  return `${Math.round(bytes / 2 ** 20)} MB`;
}

/** Which GPU the page draws on (drawing.js): the choice, and the GPU's name. */
function makeGpuPicker() {
  gpuPicker = document.createElement("label");
  gpuPicker.className = "status-gpu";
  gpuPicker.title = `The page draws on ${drawingGpu}. On a laptop the built-in GPU shows the screen; if the frame stays black on the dedicated one, use the built-in one. Changing it loads the page again.`;
  const select = document.createElement("select");
  for (const [value, label] of Object.entries(GPU_CHOICES)) select.append(new Option(label, value, false, value === gpuChoice()));
  select.addEventListener("change", () => setGpuChoice(select.value));
  const name = document.createElement("span");
  name.textContent = drawingGpu;
  gpuPicker.append(select, name);
  return gpuPicker;
}
