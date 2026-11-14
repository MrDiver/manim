// Thumbnails along the clip bars, like a video editor's filmstrip.
//
// A bar gets one tile per THUMB_WIDTH pixels; a picture is drawn per GRID
// seconds of the scene and repeated over its tiles (/api/thumbnail, by the
// clip's prepared scene and that time, so moving a clip keeps them). The
// header says how many are still to draw. Only tiles scrolled into view are fetched,
// one at a time and never while playing, so they do not hold up frames.

const THUMB_WIDTH = 64; // pixels per tile, at the bar's height a 16:9 frame
const GRID = 10; // seconds of a scene per picture
const loaded = new Map(); // session:scene:time: object URL of the image
const byScene = new Map(); // scene uid: [[time, object URL]] drawn

/** The drawn tile of `scene` nearest to `at`, or null. */
function nearest(scene, at) {
  let best = null, distance = Infinity;
  for (const [time, url] of byScene.get(String(scene)) ?? []) {
    if (Math.abs(time - at) < distance) [best, distance] = [url, Math.abs(time - at)];
  }
  return best;
}
const queue = [];
let busy = false;
let page = null;

const watcher = new IntersectionObserver(
  (entries) => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      watcher.unobserve(entry.target);
      request(entry.target);
    }
  },
  { rootMargin: "0px 200px" },
);

export function initThumbs(shared) {
  page = shared;
}

/** Fill `bar` (a clip bar `pixels` wide) with tiles of `clip` (index `index`). */
export function thumbnails(bar, clip, index, pixels) {
  if (!clip.entry || clip.length <= 0) return;
  const { session, fps, width } = page.state.timeline;
  const pictureWidth = Math.max(32, Math.round((width ?? 1920) / 8)); // 1/8 of the output's width
  const strip = document.createElement("div");
  strip.className = "thumbs";
  const count = Math.min(200, Math.max(1, Math.floor(pixels / THUMB_WIDTH)));
  const cutIn = clip.entry.cut?.[0] ?? 0;
  const cutOut = clip.entry.cut?.[1] ?? clip.length;
  const seconds = (clip.end ?? clip.start + (cutOut - cutIn) / clip.entry.speed) - clip.start;
  // One picture per GRID seconds of the scene (the middle of each
  // stretch), repeated over the tiles in it: few pictures to draw, the
  // same at every zoom. Kept by scene and time, not by clip, so moving,
  // adding or removing clips draws nothing again; only a scene prepared
  // anew (a new uid) gets new pictures.
  const span = cutOut - cutIn;
  for (let tile = 0; tile < count; tile++) {
    const time = cutIn + (((tile + 0.5) * seconds) / count) * clip.entry.speed;
    const stretch = Math.min(Math.floor((time - cutIn) / GRID), Math.max(0, Math.ceil(span / GRID) - 1));
    const at = cutIn + (span < GRID ? span / 2 : Math.min(span, (stretch + 0.5) * GRID));
    const frameAt = Math.round(at * fps) / fps;
    const image = document.createElement("img");
    image.alt = "";
    image.draggable = false;
    image.dataset.key = `${session}:${clip.scene}:${frameAt}`;
    image.dataset.url = `/api/thumbnail?clip=${index}&scene=${clip.scene}&at=${frameAt}&s=${session}&w=${pictureWidth}`;
    image.dataset.scene = clip.scene;
    image.dataset.at = at;
    const known = loaded.get(image.dataset.key);
    if (known) image.src = known;
    else {
      const near = nearest(clip.scene, at);
      if (near) image.src = near;
      watcher.observe(image);
    }
    strip.append(image);
  }
  bar.prepend(strip);
}

function request(image) {
  queue.push(image);
  showWork();
  if (!busy) next();
}

/** The header's status: how many pictures are still to draw. */
function showWork() {
  const work = document.getElementById("work");
  if (!work) return;
  const waiting = new Set(queue.filter((image) => image.isConnected && !loaded.has(image.dataset.key)).map((image) => image.dataset.key)).size;
  work.textContent = waiting ? `Drawing ${waiting} thumbnail${waiting === 1 ? "" : "s"}…` : "";
}

async function next() {
  busy = true;
  while (queue.length) {
    while (page.state.playing || page.state.dragging) await new Promise((resolve) => setTimeout(resolve, 250));
    const image = queue.shift();
    if (!image.isConnected) continue; // redrawn meanwhile
    const key = image.dataset.key;
    showWork();
    try {
      if (!loaded.has(key)) {
        const response = await fetch(image.dataset.url);
        if (!response.ok) continue;
        loaded.set(key, URL.createObjectURL(await response.blob()));
        const times = byScene.get(image.dataset.scene) ?? [];
        times.push([Number(image.dataset.at), loaded.get(key)]);
        byScene.set(image.dataset.scene, times);
      }
      image.src = loaded.get(key);
    } catch {
      // the server is restarting: the next draw asks again
    }
  }
  busy = false;
  showWork();
}
