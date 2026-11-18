// How a view shows the slides: drawn in the page, or as the port's
// pictures. Used by audience.html, presenter.html, player.html and
// dopesheet.html, through one function, startView.
//
// When the browser has WebGPU or WebGL2 and the renderer's WebAssembly
// package is served (/pkg, core/README.md), the view gets a BrowserRenderer
// per canvas and connects with /port?draws=1, so the port sends it scene
// changes (port/messages.py: SceneUpdate) instead of JPEG pictures. A
// BrowserRenderer draws on WebGPU where the browser offers it, else on
// WebGL2 (the WebGL2 renderer, core/src/webgl/). Otherwise, or when
// loading the package fails, the view shows the pictures.
//
// The page marks its parts with classes this module styles:
//   canvas.slide   where a slide is drawn (hidden when the view shows pictures)
//   img.slide      where a picture is shown (hidden when the view draws)
//   .fit           a canvas.slide sized to the largest 16:9 box in its
//                  container (an element with class "stage")
// and body gets the class "draws" when the view draws.
//
// `?measure=1` in the page's URL counts what the view does in
// window.measured (tests/browser/view.mjs reads it).

const style = document.createElement("style");
style.textContent = `
  canvas.slide { display: none; touch-action: none; }
  body.draws canvas.slide { display: block; }
  body.draws img.slide { display: none !important; }
  .stage { container-type: size; }
  canvas.slide.fit { position: absolute; inset: 0; margin: auto; width: min(100cqw, calc(100cqh * 16 / 9));
                     height: min(100cqh, calc(100cqw * 9 / 16)); }
`;
document.head.appendChild(style);

const measured = new URLSearchParams(location.search).has("measure")
  ? (window.measured = { updatesReceived: 0, framesDrawn: 0, drawMilliseconds: 0 })
  : null;

/**
 * Start a view: draw into `canvases` (by the port's Output name, e.g.
 * {audience: canvas, next: canvas}) when this browser can and `mayDraw`,
 * else show the port's JPEG Frames in `pictures` (img elements by Output
 * name). `look` (background, samples, effects; default: fetched) is what
 * the renderers are created with. Returns the view:
 *
 *   draws          whether it draws the slides itself
 *   connect()      a WebSocket to the port that says so (?draws=1)
 *   receive(data)  give it every binary message (an ArrayBuffer): returns
 *                  {output, empty}, the Output it was for and whether that
 *                  Output shows nothing (after the last slide)
 *   pointer(event, element)  {x, y}: where on the slide shown in
 *                  `element` the event is, as fractions of its width and
 *                  height from the top left (port/messages.py: Pointer)
 */
let connector = null;

/**
 * Where views connect instead of the server's /port: `connect(draws)`
 * returns an object that behaves like a WebSocket (onopen, onmessage,
 * onclose, send, readyState). host.js sets it when the port runs in the
 * page (Pyodide).
 */
export function setPortConnector(connect) {
  connector = connect;
}

export async function startView({ canvases, pictures = {}, mayDraw = true, look = null }) {
  let renderers = null;
  if (mayDraw) {
    try {
      renderers = await drawers(canvases, look);
    } catch (error) {
      console.info("manimx: showing pictures, this browser does not draw the slides:", error);
    }
  }
  const draws = Boolean(renderers);
  document.body.classList.toggle("draws", draws);
  window.drawsItself = draws;
  if (draws) drawEveryFrame(renderers);
  const feeds = Object.fromEntries(Object.entries(pictures).map(([output, img]) => [output, pictureFeed(img)]));
  return {
    draws,
    connect() {
      if (connector) return connector(draws);
      const socket = new WebSocket(`ws://${location.host}/port${draws ? "?draws=1" : ""}`);
      socket.binaryType = "arraybuffer";
      return socket;
    },
    receive(data) {
      if (new Uint8Array(data)[0] === SCENE_UPDATE) return { output: apply(renderers, data), empty: false };
      const { output, image } = readFrame(data);
      if (image.length && feeds[output]) feeds[output](new Blob([image], { type: "image/jpeg" }));
      return { output, empty: image.length === 0 };
    },
    pointer(event, element) {
      const box = element.getBoundingClientRect();
      // A picture is fitted into its box; a canvas is the 16:9 box itself.
      const natural = element instanceof HTMLImageElement ? [element.naturalWidth, element.naturalHeight] : [box.width, box.height];
      const scale = Math.min(box.width / natural[0], box.height / natural[1]);
      const width = natural[0] * scale, height = natural[1] * scale;
      return {
        x: (event.clientX - box.left - (box.width - width) / 2) / width,
        y: (event.clientY - box.top - (box.height - height) / 2) / height,
      };
    },
  };
}

let usedLook = null; // the look the view's renderers were made with

// Which GPU the page draws on, chosen per browser (the status bar):
// "low-power", the one built into the processor, by default, as it shows
// the screen on a laptop with two (a frame drawn on the other one must
// be handed over to it, which fails in some browsers: a black frame),
// or "high-performance", a dedicated one.
const GPU_KEY = "manimx.gpu";
export const GPU_CHOICES = { "low-power": "Built-in GPU", "high-performance": "Dedicated GPU" };

export function gpuChoice() {
  try {
    const chosen = localStorage.getItem(GPU_KEY);
    if (chosen in GPU_CHOICES) return chosen;
  } catch {
    // storage is off: the default
  }
  return "low-power";
}

/** Draw on GPU `choice` from now on: the page loads again to make its renderers anew. */
export function setGpuChoice(choice) {
  try {
    localStorage.setItem(GPU_KEY, choice);
  } catch {
    return; // not kept: nothing would change after loading again
  }
  location.reload();
}

/** The name of the GPU the page draws on, or null where it does not draw. */
export let drawingGpu = null;
const stills = new Map(); // output: {canvas, renderer}, kept: each keeps its scene
/** Still renderers at most where the page draws on WebGL2: each holds a
 * WebGL context, and a browser keeps only about sixteen, dropping the
 * oldest, which may be the view's own. Scenes past it get no thumbnail. */
const WEBGL2_STILLS = 8;
let drawsOnWebgl2 = false;

/**
 * The next SceneUpdate of a stills stream (one output per scene: the
 * page's thumbnails), drawn `width` × `height` pixels: a JPEG Blob, or
 * null where the page does not draw. Each output has its own hidden
 * canvas and renderer that keep the scene, so the next still of the same
 * scene uploads only what changed. Updates come one at a time, in order.
 */
export async function drawStill(buffer, width, height) {
  if (!usedLook) return null;
  const output = sceneUpdate(buffer).output;
  if (!stills.has(output) && drawsOnWebgl2 && stills.size >= WEBGL2_STILLS) return null;
  if (!stills.has(output)) {
    const canvas = document.createElement("canvas");
    canvas.style.cssText = "position:fixed;left:-10000px;top:0;pointer-events:none";
    document.body.append(canvas);
    const { BrowserRenderer } = await import("./pkg/_core.js");
    const effects = Uint8Array.from(atob(usedLook.effects), (c) => c.charCodeAt(0));
    stills.set(output, { canvas, renderer: BrowserRenderer.create(canvas, new Float32Array(usedLook.background), usedLook.samples, effects, gpuChoice(), "auto") });
  }
  const still = stills.get(output);
  const renderer = await still.renderer;
  const canvas = still.canvas;
  const ratio = devicePixelRatio || 1;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.style.width = `${width / ratio}px`;
    canvas.style.height = `${height / ratio}px`;
    canvas.width = width;
    canvas.height = height;
  }
  apply({ [output]: renderer }, buffer);
  renderer.draw();
  // Copied in the task that drew (the picture is still there), over the
  // look's background: the canvas leaves it transparent, a page shows it
  // through the canvas's box.
  const flat = document.createElement("canvas");
  flat.width = width;
  flat.height = height;
  const context = flat.getContext("2d");
  const [r, g, b] = usedLook.background;
  context.fillStyle = `rgb(${r * 255} ${g * 255} ${b * 255})`;
  context.fillRect(0, 0, width, height);
  context.drawImage(canvas, 0, 0);
  return new Promise((resolve) => flat.toBlob(resolve, "image/jpeg", 0.85));
}

/** A BrowserRenderer per canvas, or null without WebGPU and WebGL2. */
async function drawers(canvases, given) {
  const adapter = navigator.gpu && (await navigator.gpu.requestAdapter({ powerPreference: gpuChoice() }));
  if (!adapter && !document.createElement("canvas").getContext("webgl2")) return null;
  const { default: init, BrowserRenderer } = await import("./pkg/_core.js");
  await init();
  // The look a renderer is created with: given by the page (the playground),
  // from its host (?look=URL, the Browser app), else the Local app's /look.
  const look = given ?? await (await fetch(new URLSearchParams(location.search).get("look") ?? "/look")).json();
  usedLook = look;
  const effects = Uint8Array.from(atob(look.effects), (c) => c.charCodeAt(0));
  const renderers = {};
  for (const [output, canvas] of Object.entries(canvases)) {
    renderers[output] = await BrowserRenderer.create(canvas, new Float32Array(look.background), look.samples, effects, gpuChoice(), "auto");
  }
  // What the browser tells of the GPU (it may keep the exact model to itself).
  const { vendor = "", architecture = "", description = "" } = adapter?.info ?? {};
  const name = description || `${vendor} ${architecture}`.trim();
  drawsOnWebgl2 = Object.values(renderers)[0]?.backend() === "webgl2";
  drawingGpu = drawsOnWebgl2 ? `WebGL2${name ? ` (${name})` : ""}` : name || "a GPU";
  return renderers;
}

/**
 * A binary Frame, as port/messages.py's Frame.to_bytes writes it:
 *
 *   kind      u8              FRAME (2)
 *   output    u8 length, then that many bytes of UTF-8
 *   image     the rest: JPEG bytes (none: the Output shows nothing)
 *
 * Returns {output, image}.
 */
export function readFrame(buffer) {
  const bytes = new Uint8Array(buffer);
  if (bytes[0] !== FRAME) throw new Error("manimx: not a Frame");
  const length = bytes[1];
  return { output: new TextDecoder().decode(bytes.subarray(2, 2 + length)), image: bytes.subarray(2 + length) };
}

const FRAME = 2;

/**
 * A binary SceneUpdate, read field by field as port/messages.py's
 * SceneUpdate.to_bytes writes it (little-endian):
 *
 *   kind      u8              SCENE_UPDATE (1)
 *   output    u8 length, then that many bytes of UTF-8
 *   start     u8              0 or 1
 *   views     u8              how many views follow
 *   per view: view    u32 length, then the bytes (0: unchanged)
 *             update  u32 length, then the bytes
 *
 * Returns {output, start, views: [{view, update}]}.
 */
export function sceneUpdate(buffer) {
  const bytes = new Uint8Array(buffer);
  const data = new DataView(buffer);
  let at = 0;
  const u8 = () => bytes[at++];
  const u32 = () => { const value = data.getUint32(at, true); at += 4; return value; };
  const take = (length) => { at += length; return bytes.subarray(at - length, at); };
  if (u8() !== SCENE_UPDATE) throw new Error("manimx: not a SceneUpdate");
  const output = new TextDecoder().decode(take(u8()));
  const start = u8() !== 0;
  const views = [];
  for (let count = u8(); count > 0; count--) views.push({ view: take(u32()), update: take(u32()) });
  return { output, start, views };
}

const SCENE_UPDATE = 1;

/**
 * Give a SceneUpdate to its renderer: a new stream (start) forgets the
 * old one first; a view's settings come only when they changed. Returns
 * the update's output name.
 */
export function apply(renderers, buffer) {
  const message = sceneUpdate(buffer);
  const renderer = renderers?.[message.output];
  if (measured) measured.updatesReceived += 1;
  if (renderer) {
    if (message.start) renderer.restart();
    renderer.setViewCount(message.views.length);
    message.views.forEach(({ view, update }, index) => {
      if (view.length) renderer.view(index, view);
      renderer.update(index, update);
    });
  }
  return message.output;
}

/** Draw every renderer once per animation frame (a renderer draws only when something changed). */
function drawEveryFrame(renderers) {
  const frame = () => {
    for (const renderer of Object.values(renderers)) {
      try {
        const began = performance.now();
        if (renderer.draw() && measured) {
          measured.framesDrawn += 1;
          measured.drawMilliseconds += performance.now() - began;
        }
      } catch (error) {
        console.error("manimx: could not draw the slide:", error);
      }
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

// One picture decodes at a time; only the newest that arrived meanwhile
// is shown next. Setting src again before a picture has loaded cancels
// it, so a fast stream would never show anything (a black page).
function pictureFeed(img) {
  let shown = null, loading = false, waiting = null;
  const show = (blob) => {
    if (loading) { waiting = blob; return; }
    loading = true;
    const url = URL.createObjectURL(blob);
    img.onload = img.onerror = () => {
      if (shown) URL.revokeObjectURL(shown);
      shown = url;
      loading = false;
      if (waiting) { const next = waiting; waiting = null; show(next); }
    };
    img.src = url;
  };
  return show;
}
