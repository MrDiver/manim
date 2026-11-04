// Views that draw the slides themselves (port.py: SceneUpdate). A view
// imports this module; when the browser has WebGPU and the renderer's
// WebAssembly package is served (/pkg, core/README.md), it gets a
// BrowserRenderer per canvas and connects with /port?draws=1, so the port
// sends it scene changes instead of JPEG pictures. When the import or
// `drawers` fails, the view shows pictures as before.
//
// Used by audience.html, presenter.html and player.html.

import init, { BrowserRenderer } from "./pkg/_core.js";

/**
 * Draw the port's pictures into `canvases` (by the port's Output name:
 * {audience: canvas, next: canvas}) from now on: returns the function to
 * give each binary SceneUpdate message to, or null when this browser
 * cannot draw (no WebGPU): the view then shows pictures.
 */
export async function startDrawing(canvases) {
  const renderers = await drawers(canvases);
  if (!renderers) return null;
  drawEveryFrame(renderers);
  return (buffer) => apply(renderers, buffer);
}

/** A BrowserRenderer per canvas, or null without WebGPU. */
async function drawers(canvases) {
  if (!navigator.gpu || !(await navigator.gpu.requestAdapter())) return null;
  await init();
  const look = await (await fetch("/look")).json();
  const renderers = {};
  for (const [output, canvas] of Object.entries(canvases)) {
    renderers[output] = await BrowserRenderer.create(canvas, new Float32Array(look.background), look.samples);
  }
  return renderers;
}

/**
 * A binary SceneUpdate (SceneUpdate.to_bytes): {output, start, view, update}.
 */
function sceneUpdate(buffer) {
  const bytes = new Uint8Array(buffer);
  const n = bytes[0];
  const output = new TextDecoder().decode(bytes.subarray(1, 1 + n));
  const start = bytes[1 + n] !== 0;
  const length = new DataView(buffer).getUint32(n + 2, true);
  const at = n + 6;
  return { output, start, view: bytes.subarray(at, at + length), update: bytes.subarray(at + length) };
}

/**
 * Give a SceneUpdate to its renderer: a new stream (start) forgets the
 * old one first. Returns the update's output name.
 */
function apply(renderers, buffer) {
  const message = sceneUpdate(buffer);
  const renderer = renderers[message.output];
  window.updatesReceived = (window.updatesReceived || 0) + 1;
  if (renderer) {
    if (message.start) renderer.restart();
    renderer.view(message.view);
    renderer.update(message.update);
  }
  return message.output;
}

/**
 * Draw every renderer once per animation frame (a renderer draws only
 * when something changed). window.framesDrawn counts the frames drawn,
 * window.drawMilliseconds the time spent in them (for measuring).
 */
function drawEveryFrame(renderers) {
  window.framesDrawn = 0;
  window.drawMilliseconds = 0;
  const frame = () => {
    for (const renderer of Object.values(renderers)) {
      try {
        const began = performance.now();
        if (renderer.draw()) {
          window.framesDrawn += 1;
          window.drawMilliseconds += performance.now() - began;
        }
      } catch (error) {
        console.error("manimx: could not draw the slide:", error);
      }
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}
