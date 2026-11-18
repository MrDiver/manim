// Rendering the video in the page: the frame sink of a page that has no
// native renderer and no processes (the playground), where `manimx render`
// cannot run.
//
//   Python (apps/editor/browser.py)          the page
//   export_start ─ size, rate, look ──────▶  a BrowserRenderer of the output's size
//   export_frame(i) ─ its renders ─────────▶ beginFrame, per render its updates and
//     (weight + SceneUpdate each;            subFrame(weight), drawFrame: the
//      several with motion blur,             renders averaged, as natively
//      renderer/samples.py)
//                                            the canvas ─▶ VideoEncoder (WebCodecs)
//   export_audio ─ the mixed sound ────────▶ AudioEncoder
//                                            both ─▶ an MP4 (mp4-muxer) ─▶ download
//
// The renders of a frame are the native ones (the same rule, the same Rust
// RenderPipeline averaging them), so motion blur and the project's
// effects come out as in a native render. H.264 and AAC where the browser
// encodes them, else VP9 and Opus (an MP4 holds both).
//
// One render at a time; the status bar shows how far it is, and File →
// Cancel render stops it.

import { apply, gpuChoice } from "./drawing.js";
import { setTask } from "./statusbar.js";

const MUXER = "https://cdn.jsdelivr.net/npm/mp4-muxer@5.2.1/build/mp4-muxer.mjs";
const QUEUE = 4; // frames waiting in the encoder before the next is drawn
const KEYFRAME_SECONDS = 2;

let running = null; // { cancelled }

export const renderingNow = () => running !== null;

export function cancelRender() {
  if (running) running.cancelled = true;
}

/** Render the timeline of `editor` (the page's BrowserEditor), from
 * `start` to `end` seconds (default: all of it), into an MP4 and download it. */
export async function renderInPage(editor, { start = 0, end = null } = {}) {
  if (running) return;
  running = { cancelled: false };
  const task = (text) => setTask("render", text);
  let canvas = null;
  try {
    const plan = editor.export_start(start, end).toJs({ dict_converter: Object.fromEntries });
    const { width, height, fps, frames, sample_rate: sampleRate, audio, name, look } = plan;
    task(`Render: preparing ${width}×${height}`);
    const video = await videoCodec(width, height, fps);
    const sound = audio ? await audioCodec(sampleRate) : null;
    const { Muxer, ArrayBufferTarget } = await import(MUXER);
    const target = new ArrayBufferTarget();
    const muxer = new Muxer({
      target,
      video: { codec: video.muxer, width, height, frameRate: fps },
      ...(sound ? { audio: { codec: sound.muxer, numberOfChannels: 2, sampleRate } } : {}),
      fastStart: "in-memory",
      firstTimestampBehavior: "offset",
    });
    let failure = null;
    const encoder = new VideoEncoder({ output: (chunk, meta) => muxer.addVideoChunk(chunk, meta), error: (error) => (failure = error) });
    encoder.configure(video.config);

    // The output's own canvas, exactly its pixels (CSS size times the
    // device pixel ratio), out of sight.
    canvas = document.createElement("canvas");
    const ratio = devicePixelRatio || 1;
    canvas.style.cssText = `position:fixed;left:-100000px;top:0;width:${width / ratio}px;height:${height / ratio}px;pointer-events:none`;
    document.body.append(canvas);
    const { BrowserRenderer } = await import("./pkg/_core.js");
    const effects = Uint8Array.from(atob(look.effects), (c) => c.charCodeAt(0));
    const renderer = await BrowserRenderer.create(canvas, new Float32Array(look.background), look.samples, effects, gpuChoice(), "auto");
    const renderers = { export: renderer };

    for (let index = 0; index < frames; index++) {
      if (running.cancelled) throw new Error("cancelled");
      if (failure) throw failure;
      const renders = editor.export_frame(index);
      const list = renders.toJs();
      renders.destroy();
      renderer.beginFrame();
      for (const [weight, update] of list) {
        apply(renderers, update.slice().buffer);
        renderer.subFrame(weight);
      }
      renderer.drawFrame();
      const [drawnWidth, drawnHeight] = renderer.size();
      if (drawnWidth !== width || drawnHeight !== height) {
        throw new Error(`the page drew ${drawnWidth}×${drawnHeight} instead of ${width}×${height} (zoom the page to 100 %)`);
      }
      // Taken in the task that drew it, while the picture is in the canvas.
      const frame = new VideoFrame(canvas, { timestamp: Math.round((index * 1e6) / fps), duration: Math.round(1e6 / fps) });
      encoder.encode(frame, { keyFrame: index % Math.max(1, Math.round(KEYFRAME_SECONDS * fps)) === 0 });
      frame.close();
      task(`Render: frame ${index + 1} of ${frames}`);
      while (encoder.encodeQueueSize > QUEUE) await new Promise((resolve) => setTimeout(resolve, 1));
      await new Promise((resolve) => setTimeout(resolve, 0)); // let the page breathe
    }
    await encoder.flush();
    if (sound) {
      task("Render: the sound");
      await encodeSound(editor, sound, sampleRate, muxer);
    }
    muxer.finalize();
    download(new Blob([target.buffer], { type: "video/mp4" }), `${name || "render"}.mp4`);
    task("");
    return true;
  } catch (error) {
    task("");
    if (String(error.message ?? error) !== "cancelled") {
      console.error("manimx: the render failed:", error);
      alert(`The render failed: ${error.message ?? error}`);
    }
    return false;
  } finally {
    canvas?.remove();
    running = null;
  }
}

/** The first video codec the browser encodes at this size: H.264, else VP9. */
async function videoCodec(width, height, fps) {
  const bitrate = Math.round(width * height * fps * 0.1); // about 12 Mbit/s at 1080p60
  const choices = [
    { codec: "avc1.640033", muxer: "avc", extra: { avc: { format: "avc" } } },
    { codec: "vp09.00.40.08", muxer: "vp9", extra: {} },
  ];
  for (const choice of choices) {
    const config = { codec: choice.codec, width, height, bitrate, framerate: fps, ...choice.extra };
    if ((await VideoEncoder.isConfigSupported(config)).supported) return { config, muxer: choice.muxer };
  }
  throw new Error("this browser encodes neither H.264 nor VP9 video (WebCodecs)");
}

/** The first audio codec the browser encodes: AAC, else Opus; null without either. */
async function audioCodec(sampleRate) {
  for (const [codec, muxer] of [["mp4a.40.2", "aac"], ["opus", "opus"]]) {
    const config = { codec, sampleRate, numberOfChannels: 2, bitrate: 192_000 };
    if ((await AudioEncoder.isConfigSupported(config)).supported) return { config, muxer };
  }
  console.warn("manimx: this browser encodes no AAC or Opus: the render has no sound");
  return null;
}

/** Encode the render's mixed sound (export_audio: stereo float32, interleaved). */
async function encodeSound(editor, sound, sampleRate, muxer) {
  const bytes = editor.export_audio();
  const samples = new Float32Array(bytes.toJs().slice().buffer);
  bytes.destroy();
  let failure = null;
  const encoder = new AudioEncoder({ output: (chunk, meta) => muxer.addAudioChunk(chunk, meta), error: (error) => (failure = error) });
  encoder.configure(sound.config);
  const block = Math.round(sampleRate / 10); // frames per AudioData
  for (let at = 0; at < samples.length / 2; at += block) {
    const count = Math.min(block, samples.length / 2 - at);
    const data = new AudioData({
      format: "f32",
      sampleRate,
      numberOfFrames: count,
      numberOfChannels: 2,
      timestamp: Math.round((at * 1e6) / sampleRate),
      data: samples.subarray(2 * at, 2 * (at + count)),
    });
    encoder.encode(data);
    data.close();
    if (failure) throw failure;
  }
  await encoder.flush();
}

function download(blob, name) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 60_000);
}
