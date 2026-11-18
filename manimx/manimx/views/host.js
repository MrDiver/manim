// Who answers the editor page: the server (`manimx ui`), or Python in
// the page itself (a static site, e.g. GitHub Pages: ADR-0003 step 4).
//
// The page is the same either way. With the server, this module does
// nothing. In the page alone (the build marks index.html with
// <meta name="manimx-host" content="browser">, or ?host=browser), it
//
//   1. picks where the project is kept (stores.js): a real folder where
//      the browser can open one (Chrome, Edge), else IndexedDB;
//   2. loads Pyodide and manimx built without the renderer, and copies
//      the project into Pyodide's file system (/project);
//   3. answers the page's fetch("/api/...") with Python
//      (apps/editor/browser.py: the server's own API) and its port socket
//      with the port in the page (drawing.js: setPortConnector);
//   4. after every answer, copies the files Python wrote back to the store.
//
// The File menu (menubar.js) gets the project's entries: start a new
// project from the example, open a folder, import a ZIP (replacing the
// project), download it as a ZIP, go back to browser storage. An empty
// store or folder gets the example project (example.zip, next to the page).

import { setPortConnector } from "./drawing.js";
import { drawRenders, initPageDraw } from "./pagedraw.js";
import { cancelRender, renderInPage, renderingNow } from "./export.js";
import { addMenuItems, setRenderAction } from "./menubar.js";
import { setPageMemory } from "./statusbar.js";
import { BrowserStore, FolderStore, foldersWork, forgetFolder } from "./stores.js";

const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.7/full/";
const ROOT = "/project";
const SAMPLE_RATE = 48000; // what sounds are decoded at (animation/audio.py: DEFAULT_SAMPLE_RATE)

const inPage = document.querySelector('meta[name="manimx-host"]')?.content === "browser" || new URLSearchParams(location.search).get("host") === "browser";

/** Resolves when the page may ask its questions (at once with the server). */
export const ready = inPage ? startInPage() : Promise.resolve();

let pyodide = null, editor = null, store = null, syncing = Promise.resolve();

async function startInPage() {
  const screen = startScreen();
  const python = loadPython((text) => screen.say(text));
  store = await chooseStore(screen);
  screen.say(`Loading manimx… (project: ${store.name})`);
  await python;
  screen.say("Reading the project…");
  try {
    await copyIn();
  } catch (error) {
    screen.fail(error.message);
    throw error;
  }
  screen.say("Decoding sounds…");
  const browser = pyodide.pyimport("manimx.apps.editor.browser");
  for (const path of browser.sound_files(ROOT).toJs()) await decodeSound(path, pyodide.FS.readFile(`${ROOT}/${path}`));
  screen.say("Preparing scenes…");
  const socket = pageSocket();
  try {
    editor = pyodide.pyimport("manimx.apps.editor.browser").BrowserEditor(ROOT, socket.post);
  } catch (error) {
    screen.fail(`The project does not load: ${error.message.split("\n").slice(-2).join(" ")}`);
    // A copy kept in this browser from an older manimx may not load any more: let it go.
    if (store.kind === "browser") {
      screen.offer("Start over with the example project", async () => {
        if (!confirm("Throw away the project kept in this browser and start with the example? It cannot be downloaded while it does not load.")) return;
        await store.clear();
        location.reload();
      });
    }
    throw error;
  }
  window.manimxEditor = editor; // for tests and the console
  initPageDraw((name) => editor.forget(name)); // a given-up target's stream starts anew
  // Rendering here: the page draws and encodes the video itself (export.js).
  setRenderAction(() => renderInPage(editor));
  addMenuItems("File", [{ label: "Cancel render", action: cancelRender, enabled: renderingNow }]);
  await sync();
  installFetch();
  setPortConnector(() => socket.open());
  projectMenu();
  screen.close();
  noticeWithoutWebGPU();
}

/** In the page the frame is drawn with WebGPU or WebGL2 (Python cannot
 * draw here): where the browser has neither, say so over the frame instead
 * of showing it black. Editing, the timeline and sound still work. */
async function noticeWithoutWebGPU() {
  if (navigator.gpu && (await navigator.gpu.requestAdapter().catch(() => null))) return;
  if (document.createElement("canvas").getContext("webgl2")) return;
  const notice = document.createElement("div");
  notice.className = "no-webgpu";
  const linux = /Linux/.test(navigator.userAgent) && !/Android/.test(navigator.userAgent);
  notice.innerHTML = `<p><strong>This browser draws no frames here: it offers neither WebGPU nor WebGL2.</strong></p>
    <p>${linux
      ? "Turn on hardware acceleration in the browser's settings, or use a current Chrome, Chromium or Firefox."
      : "Use a current Chrome, Edge, Safari or Firefox."}</p>
    <p>Or run the editor on your computer (<code>manimx ui</code>): there Python draws the frames.</p>
    <p>Editing, the timeline and sound work without it.</p>`;
  document.getElementById("picture")?.append(notice);
}

// -- 1. the store -----------------------------------------------------------------------

async function chooseStore(screen) {
  const remembered = await FolderStore.remembered().catch(() => null);
  if (remembered?.granted) return remembered.store;
  if (!foldersWork) return new BrowserStore();
  return screen.choose([
    ...(remembered ? [[`Open “${remembered.store.name}” again`, async () => ((await remembered.store.allow()) ? remembered.store : null)]] : []),
    ["Open a project folder…", () => FolderStore.pick()],
    ["Keep the project in this browser", async () => new BrowserStore()],
  ]);
}

// -- 2. Python and the files ------------------------------------------------------------

async function loadPython(say) {
  const { loadPyodide } = await import(`${PYODIDE}pyodide.mjs`);
  pyodide = await loadPyodide({ indexURL: PYODIDE });
  say("Loading numpy and Pillow…");
  await pyodide.loadPackage(["numpy", "pillow", "typing-extensions", "micropip"]);
  // Never from the browser's cache: a new build keeps the wheel's name.
  const { wheels } = await (await fetch("editor.json", { cache: "no-store" })).json();
  pyodide.FS.mkdirTree("/wheels");
  for (const wheel of wheels) { // manimx, and what Pyodide lacks (Typst)
    const bytes = new Uint8Array(await (await fetch(wheel, { cache: "no-store" })).arrayBuffer());
    pyodide.FS.writeFile(`/wheels/${wheel}`, bytes);
    await pyodide.pyimport("micropip").install.callKwargs(`emfs:/wheels/${wheel}`, { deps: false });
  }
  pyodide.FS.mkdirTree(ROOT);
  setPageMemory(() => pyodide._module.HEAP8.length); // the WebAssembly memory Python runs in
}

async function copyIn() {
  const files = await store.files();
  if (!files.some(([path]) => path === "manimx.json")) {
    if (files.length) throw new Error(`“${store.name}” holds no manimx.json: open a manimx project's folder, or an empty one for the example`);
    const example = new Uint8Array(await (await fetch("example.zip", { cache: "no-store" })).arrayBuffer());
    const written = pyodide.pyimport("manimx.apps.editor.browser").unzip_project(example, ROOT).toJs();
    for (const path of written) await store.write(path, pyodide.FS.readFile(`${ROOT}/${path}`));
    return;
  }
  for (const [path, bytes] of files) {
    pyodide.FS.mkdirTree(`${ROOT}/${path.split("/").slice(0, -1).join("/")}`);
    pyodide.FS.writeFile(`${ROOT}/${path}`, bytes);
  }
}

/** Copy what Python wrote since the last time to the store, in order. */
function sync() {
  syncing = syncing.then(async () => {
    const [written, removed] = editor.changes().toJs();
    for (const path of written) await store.write(path, pyodide.FS.readFile(`${ROOT}/${path}`));
    for (const path of removed) await store.remove(path);
  }).catch((error) => console.error("manimx: the project could not be saved:", error));
  return syncing;
}

// -- 3. the page's questions ------------------------------------------------------------

function installFetch() {
  const fetchFromNetwork = window.fetch.bind(window);
  window.fetch = async (input, init = {}) => {
    const target = typeof input === "string" ? input : null;
    if (!target || !(target.startsWith("/api/") || target === "/look")) return fetchFromNetwork(input, init);
    const method = (init.method ?? "GET").toUpperCase();
    if (target.startsWith("/api/thumbnail")) return thumbnail(target);
    const body = await bytesOf(init.body);
    let answer;
    try {
      answer = editor.request(method, target, body).toJs();
    } catch (error) {
      return new Response(JSON.stringify({ error: String(error.message ?? error) }), { status: 500, headers: { "Content-Type": "application/json" } });
    }
    const [status, type, data] = answer;
    if (target.startsWith("/api/asset") && status === 200) {
      // A sound saved to the project: decoded here, before an edit places it (Python has no ffmpeg).
      await decodeSound(JSON.parse(new TextDecoder().decode(data)).file, body);
    }
    if (method === "POST") sync();
    return new Response(status === 204 ? null : data.slice(), { status, headers: { "Content-Type": type } });
  };
}

/**
 * A clip's thumbnail (thumbs.js asks /api/thumbnail): Python gives the
 * clip's frame as a SceneUpdate, the browser renderer draws it. The
 * server draws it natively; the page has only this renderer.
 */
async function thumbnail(target) {
  const query = new URL(target, location.href).searchParams;
  const scene = Number(query.get("scene"));
  const answer = editor.thumbnail(Number(query.get("clip")), scene, Number(query.get("at")));
  if (!answer) return new Response(JSON.stringify({ error: "the clip shows another scene now" }), { status: 400 });
  const renders = answer.toJs();
  answer.destroy();
  const width = Number(query.get("w")) || 128;
  const { width: full, height: high } = editor.size().toJs({ dict_converter: Object.fromEntries });
  const height = Math.round((width * high) / full);
  const look = editor.preview_look().toJs({ dict_converter: Object.fromEntries });
  const canvas = await drawRenders(`thumbnail-${scene}`, renders, width, height, look);
  // Copied in the task that drew it, over the look's background (the canvas
  // leaves it transparent, a page shows it through the canvas's box).
  const flat = document.createElement("canvas");
  flat.width = width;
  flat.height = height;
  const context = flat.getContext("2d");
  const [r, g, b] = look.background;
  context.fillStyle = `rgb(${r * 255} ${g * 255} ${b * 255})`;
  context.fillRect(0, 0, width, height);
  context.drawImage(canvas, 0, 0);
  const blob = await new Promise((resolve) => flat.toBlob(resolve, "image/jpeg", 0.85));
  return new Response(blob, { headers: { "Content-Type": "image/jpeg" } });
}

/**
 * Decode a sound file of the project with the browser's own decoder and
 * hand its samples to Python (apps/editor/browser.py: register_sound),
 * which reads them where it would run ffmpeg.
 */
async function decodeSound(path, bytes) {
  try {
    const context = new OfflineAudioContext(2, 1, SAMPLE_RATE);
    const decoded = await context.decodeAudioData(bytes.slice().buffer);
    const left = decoded.getChannelData(0), right = decoded.getChannelData(decoded.numberOfChannels > 1 ? 1 : 0);
    const samples = new Float32Array(left.length * 2);
    for (let index = 0; index < left.length; index++) {
      samples[2 * index] = left[index];
      samples[2 * index + 1] = right[index];
    }
    pyodide.pyimport("manimx.apps.editor.browser").register_sound(`${ROOT}/${path}`, new Uint8Array(samples.buffer), SAMPLE_RATE);
  } catch (error) {
    console.warn(`manimx: this browser cannot decode ${path}:`, error);
  }
}

async function bytesOf(body) {
  if (body === undefined || body === null) return new Uint8Array();
  if (typeof body === "string") return new TextEncoder().encode(body);
  if (body instanceof Blob) return new Uint8Array(await body.arrayBuffer());
  if (body instanceof ArrayBuffer) return new Uint8Array(body);
  if (ArrayBuffer.isView(body)) return new Uint8Array(body.buffer, body.byteOffset, body.byteLength);
  throw new TypeError("manimx: a request body the page cannot send to Python");
}

/** The port in the page, looking like the server's WebSocket to drawing.js and app.js. */
function pageSocket() {
  let socket = null;
  return {
    post(data) {
      if (!socket) return; // before the view connected: it is greeted on connecting
      if (typeof data === "string") {
        socket.onmessage?.({ data });
        return;
      }
      const bytes = data.toJs();
      const copy = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
      data.destroy();
      socket.onmessage?.({ data: copy });
    },
    open() {
      socket = {
        readyState: WebSocket.OPEN,
        binaryType: "arraybuffer",
        send: (text) => editor.receive(text),
        close() {},
      };
      // Greeted first (the whole scene: the port's first greeting went
      // nowhere), then open: the page's first Seek is a change of that.
      setTimeout(() => {
        editor.reconnect();
        socket.onopen?.();
      });
      return socket;
    },
  };
}

// -- 4. the project menu ----------------------------------------------------------------

/** The project's entries of the File menu (menubar.js): where it is kept
 * and moving it in and out. */
function projectMenu() {
  const kept = store.kind === "folder" ? `the folder “${store.name}”` : "this browser";
  addMenuItems("File", [
    { label: "New project from the example", action: startOver },
    ...(foldersWork ? [{ label: "Open a folder…", action: openFolder }] : []),
    { label: "Import a ZIP…", action: importZip },
    { label: "Download as ZIP", action: download },
    ...(store.kind === "folder" ? [{ label: "Keep in this browser instead", action: keepInBrowser }] : []),
    { label: `Kept in ${kept}`, action: () => {}, enabled: () => false },
    null,
  ], { first: true });
}

async function startOver() {
  const where = store.kind === "folder" ? `the folder “${store.name}”: files of the same name are replaced` : "this browser: the project kept here is thrown away (download it first to keep it)";
  if (!confirm(`Start a new project from the example in ${where}?`)) return;
  await syncing;
  if (store.kind === "folder") {
    const example = new Uint8Array(await (await fetch("example.zip", { cache: "no-store" })).arrayBuffer());
    const target = "/example";
    const written = pyodide.pyimport("manimx.apps.editor.browser").unzip_project(example, target).toJs();
    for (const path of written) await store.write(path, pyodide.FS.readFile(`${target}/${path}`));
  } else {
    await store.clear(); // an empty store gets the example when the page loads
  }
  location.reload();
}

async function openFolder() {
  await FolderStore.pick();
  location.reload();
}

async function keepInBrowser() {
  await forgetFolder();
  location.reload();
}

async function download() {
  await syncing;
  const data = pyodide.pyimport("manimx.apps.editor.browser").zip_project(ROOT).toJs();
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([data], { type: "application/zip" }));
  link.download = `${document.getElementById("title").textContent || "project"}.zip`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
}

function importZip() {
  const input = document.createElement("input");
  input.type = "file";
  input.accept = ".zip,application/zip";
  input.addEventListener("change", async () => {
    const file = input.files[0];
    if (!file) return;
    if (store.kind === "folder" && !confirm(`Unpack ${file.name} into the folder “${store.name}”? Files of the same name are replaced.`)) return;
    if (store.kind === "browser" && !confirm(`Replace the project in this browser with ${file.name}?`)) return;
    await syncing;
    const target = "/import";
    pyodide.runPython(`import shutil; shutil.rmtree("${target}", ignore_errors=True)`);
    const written = pyodide.pyimport("manimx.apps.editor.browser").unzip_project(new Uint8Array(await file.arrayBuffer()), target).toJs();
    if (!written.includes("manimx.json")) {
      alert(`${file.name} holds no manimx.json: it is not a manimx project.`);
      return;
    }
    await store.clear();
    for (const path of written) await store.write(path, pyodide.FS.readFile(`${target}/${path}`));
    location.reload();
  });
  input.click();
}

// -- the start screen -------------------------------------------------------------------

function startScreen() {
  const screen = document.createElement("div");
  screen.className = "host-start";
  const box = document.createElement("div");
  const title = document.createElement("h2");
  title.textContent = "manimx";
  const text = document.createElement("p");
  text.textContent = "Starting…";
  box.append(title, text);
  screen.append(box);
  document.body.append(screen);
  return {
    say(message) {
      text.textContent = message;
    },
    fail(message) {
      text.textContent = message;
      text.style.color = "var(--problem)";
    },
    offer(label, action) {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = label;
      button.addEventListener("click", action);
      box.append(button);
    },
    choose(choices) {
      text.textContent = "Where is your project? A folder on disk is edited in place; the browser keeps a copy (download it as a ZIP).";
      return new Promise((resolve) => {
        const buttons = choices.map(([label, pick], index) => {
          const button = document.createElement("button");
          button.type = "button";
          button.textContent = label;
          if (index === 0) button.className = "primary";
          button.addEventListener("click", async () => {
            try {
              const chosen = await pick();
              if (!chosen) return;
              buttons.forEach((item) => item.remove());
              resolve(chosen);
            } catch (error) {
              if (error.name !== "AbortError") text.textContent = String(error.message ?? error);
            }
          });
          return button;
        });
        box.append(...buttons);
      });
    },
    close() {
      screen.remove();
    },
  };
}
