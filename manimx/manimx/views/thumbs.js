// Thumbnails along the clip bars, like a video editor's filmstrip.
//
// A bar gets one tile per THUMB_WIDTH pixels; each shows the clip alone at
// the scene's playing time near the tile's middle, on a grid that changes
// by powers of two with the zoom (/api/thumbnail, by the
// clip's prepared scene and that time, so moving a clip keeps them, and
// the browser keeps them too). Only tiles scrolled into view are fetched,
// one at a time and never while playing, so they do not hold up frames.

const THUMB_WIDTH = 64; // pixels per tile, at the bar's height a 16:9 frame
const loaded = new Map(); // url: object URL of the image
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
  const { session, fps } = page.state.timeline;
  const strip = document.createElement("div");
  strip.className = "thumbs";
  const count = Math.min(200, Math.max(1, Math.floor(pixels / THUMB_WIDTH)));
  const cutIn = clip.entry.cut?.[0] ?? 0;
  const cutOut = clip.entry.cut?.[1] ?? clip.length;
  const seconds = (clip.end ?? clip.start + (cutOut - cutIn) / clip.entry.speed) - clip.start;
  // Times on a grid that changes only by powers of two with the zoom, so
  // zooming finds most tiles already drawn; a tile not drawn yet shows the
  // nearest drawn one of the same scene meanwhile.
  const grid = Math.max(1 / fps, 2 ** Math.ceil(Math.log2((seconds * clip.entry.speed) / count)));
  for (let tile = 0; tile < count; tile++) {
    const offset = ((tile + 0.5) * seconds) / count;
    const at = Math.min(cutOut, Math.round((cutIn + offset * clip.entry.speed) / grid) * grid);
    const image = document.createElement("img");
    image.alt = "";
    image.draggable = false;
    image.dataset.url = `/api/thumbnail?clip=${index}&scene=${clip.scene}&at=${Math.round(at * fps) / fps}&s=${session}&w=${THUMB_WIDTH}`;
    image.dataset.scene = clip.scene;
    image.dataset.at = at;
    const known = loaded.get(image.dataset.url);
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
  if (!busy) next();
}

async function next() {
  busy = true;
  while (queue.length) {
    while (page.state.playing || page.state.dragging) await new Promise((resolve) => setTimeout(resolve, 250));
    const image = queue.shift();
    if (!image.isConnected) continue; // redrawn meanwhile
    const url = image.dataset.url;
    try {
      if (!loaded.has(url)) {
        const response = await fetch(url);
        if (!response.ok) continue;
        loaded.set(url, URL.createObjectURL(await response.blob()));
        const times = byScene.get(image.dataset.scene) ?? [];
        times.push([Number(image.dataset.at), loaded.get(url)]);
        byScene.set(image.dataset.scene, times);
      }
      image.src = loaded.get(url);
    } catch {
      // the server is restarting: the next draw asks again
    }
  }
  busy = false;
}
