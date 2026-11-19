// What the page draws itself where there is no native renderer (the
// browser app): the thumbnails and the renders. Each is a named target
// with its own canvas and BrowserRenderer, which keeps the target's scene,
// so a frame brings only what changed since the target's last one.
//
//   drawRenders(name, renders, width, height, look)  →  the target's canvas
//   drawJpeg(name, renders, width, height, look)     →  a JPEG of it (thumbnails)
//
// `look` (background, samples, effects, as /look gives them) makes the
// target's renderer when it is new: the preview's for thumbnails, the
// project's for a render.
//
// A frame is its renders, each a weight and a SceneUpdate (several with
// motion blur), as Python's BrowserEditor gives them (apps/editor/
// browser.py: thumbnail, export_frame); the renderer averages them as the
// native pipeline does. The canvas holds the frame in the task that drew
// it: copy it then (a JPEG, a VideoFrame).
//
// Every target holds a WebGL context under WebGL2, and a browser keeps
// only about sixteen, dropping the oldest, which may be the preview's.
// So at most TARGETS targets are kept on WebGL2: past it the one drawn
// longest ago is given up, and Python is told (`forget`) so that its next
// frame starts a new stream.

import { apply, gpuChoice } from "./drawing.js";

const TARGETS = 8; // kept at most on WebGL2
const targets = new Map(); // name: { canvas, renderer (a promise), size, used }
let forgetting = null; // forget(name): tell Python a target was given up
let tick = 0;

/** Whom to tell that a target was given up (its stream must start anew). */
export function initPageDraw(forget) {
  forgetting = forget;
}

/** Draw a frame of `renders` into target `name`, `width` × `height` pixels; its canvas. */
export async function drawRenders(name, renders, width, height, look) {
  const target = await targetNamed(name, look);
  const renderer = await target.renderer;
  if (target.size !== `${width}x${height}`) {
    renderer.setPixels(width, height);
    target.size = `${width}x${height}`;
  }
  target.used = ++tick;
  renderer.beginFrame();
  for (const [weight, update] of renders) {
    apply({ [name]: renderer }, update.slice().buffer);
    renderer.subFrame(weight);
  }
  renderer.drawFrame();
  return target.canvas;
}

/** A frame of `renders` drawn into target `name`, as a JPEG over the look's
 * background (the canvas leaves it transparent: a page shows the
 * background through the canvas's box, a picture must hold it). */
export async function drawJpeg(name, renders, width, height, look) {
  const canvas = await drawRenders(name, renders, width, height, look);
  const flat = document.createElement("canvas"); // copied in the task that drew it
  flat.width = width;
  flat.height = height;
  const context = flat.getContext("2d");
  const [r, g, b] = look.background;
  context.fillStyle = `rgb(${r * 255} ${g * 255} ${b * 255})`;
  context.fillRect(0, 0, width, height);
  context.drawImage(canvas, 0, 0);
  return new Promise((resolve) => flat.toBlob(resolve, "image/jpeg", 0.85));
}

/** Give target `name` up (a render that ended): its canvas and renderer go. */
export function release(name) {
  const target = targets.get(name);
  if (!target) return;
  targets.delete(name);
  target.canvas.remove();
  target.renderer.then((renderer) => renderer.free()).catch(() => {});
  forgetting?.(name);
}

async function targetNamed(name, look) {
  if (targets.has(name)) return targets.get(name);
  const first = targets.values().next().value;
  if (first && (await first.renderer).backend() === "webgl2" && targets.size >= TARGETS) {
    const oldest = [...targets.entries()].filter(([key]) => key !== name).sort((a, b) => a[1].used - b[1].used)[0];
    if (oldest) release(oldest[0]);
  }
  const canvas = document.createElement("canvas");
  canvas.style.cssText = "position:fixed;left:-100000px;top:0;width:64px;height:36px;pointer-events:none";
  document.body.append(canvas);
  const effects = Uint8Array.from(atob(look.effects), (c) => c.charCodeAt(0));
  const renderer = import("./pkg/_core.js").then(({ BrowserRenderer }) =>
    BrowserRenderer.create(canvas, new Float32Array(look.background), look.samples, effects, gpuChoice(), "auto"),
  );
  const target = { canvas, renderer, size: null, used: ++tick };
  targets.set(name, target);
  return target;
}
