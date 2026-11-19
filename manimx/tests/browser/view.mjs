// The browser half of tests/test_views_draw.py: open a view of a running
// `manimx present` in headless Chromium, with or without a GPU to draw
// with (WebGPU, WebGL2), let it
// run, press keys, and print what it did as JSON; save a screenshot.
//
//   node view.mjs <playwright-core folder> <url> <webgpu: 1|0> <ratio> <css width> <css height> <seconds> <out.png> [keys...]
//
// Keys are pressed one after the other, a second apart (a single key:
// measuring starts 0.1 s after it, to catch what it starts); "reload" reloads
// the page instead. Prints {draws, frames, fps, errors}: whether the view
// drew the slides itself, and the frames it drew per second over the
// last <seconds>.

import { createRequire } from "node:module";

const [playwright, url, webgpu, ratio, width, height, seconds, out, ...keys] = process.argv.slice(2);
const { chromium } = createRequire(import.meta.url)(playwright);

const args = webgpu === "1"
    ? ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-angle=vulkan", "--ignore-gpu-blocklist"]
    // Neither WebGPU nor WebGL2 (the page draws with either): pictures.
    : ["--disable-webgpu", "--disable-features=WebGPU", "--disable-webgl", "--disable-3d-apis"];
const browser = await chromium.launch({ headless: true, args });
try {
    const context = await browser.newContext({ viewport: { width: Number(width), height: Number(height) }, deviceScaleFactor: Number(ratio) });
    const page = await context.newPage();
    const errors = [];
    page.on("console", (message) => { if (message.type() === "error") errors.push(message.text()); });
    page.on("pageerror", (error) => errors.push(String(error)));
    const ready = async () => {
        await page.waitForFunction(() => window.drawsItself !== undefined, null, { timeout: 60000 });
        await page.waitForTimeout(1000);
    };
    // ?measure=1: the view counts what it draws in window.measured (drawing.js).
    await page.goto(url + (url.includes("?") ? "&" : "?") + "measure=1");
    await ready();
    for (const key of keys) {
        if (key === "reload") {
            await page.reload();
            await ready();
        } else if (key.startsWith("seek:")) {  // the Player's scrub bar
            await page.evaluate((time) => {
                const scrub = document.getElementById("scrub");
                scrub.value = time;
                scrub.dispatchEvent(new Event("input"));
            }, Number(key.slice(5)));
            await page.waitForTimeout(1000);
        } else {
            await page.keyboard.press(key);
            await page.waitForTimeout(keys.length > 1 ? 1000 : 100);
        }
    }
    const draws = await page.evaluate(() => window.drawsItself);
    const counts = () => page.evaluate(() => {
        const measured = window.measured || {};
        return [measured.framesDrawn || 0, measured.updatesReceived || 0, measured.drawMilliseconds || 0];
    });
    const animationFrames = page.evaluate((ms) => new Promise((resolve) => {
        let n = 0; const end = performance.now() + ms;
        const go = () => { n++; if (performance.now() < end) requestAnimationFrame(go); else resolve(n); };
        requestAnimationFrame(go);
    }), Number(seconds) * 1000);
    const before = await counts();
    const shown = await animationFrames;
    const after = await counts();
    const frames = after[0] - before[0];
    await page.screenshot({ path: out });
    console.log(JSON.stringify({
        draws, frames, fps: frames / Number(seconds),
        updatesPerSecond: (after[1] - before[1]) / Number(seconds),
        animationFramesPerSecond: shown / Number(seconds),
        drawMs: frames ? (after[2] - before[2]) / frames : 0,
        errors,
    }));
} finally {
    await browser.close();
}
