// The browser half of tests/test_browser_renderer.py: open the test page
// in headless Chromium with WebGPU at a device pixel ratio, wait until it
// has drawn the whole stream, and save the canvas as a PNG.
//
//   node screenshot.mjs <playwright-core folder> <url> <ratio> <css width> <css height> <out.png>

import { createRequire } from "node:module";

const [playwright, url, ratio, width, height, out] = process.argv.slice(2);
const { chromium } = createRequire(import.meta.url)(playwright);

// The WebGL2 renderer (`renderer=webgl2` in the URL) runs in Chromium as
// a user starts it, without the switches that turn WebGPU on.
const webgl2 = new URL(url).searchParams.get("renderer") === "webgl2";
const browser = await chromium.launch({
    headless: true,
    args: webgl2 ? [] : ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-angle=vulkan", "--ignore-gpu-blocklist"],
});
try {
    const context = await browser.newContext({
        viewport: { width: Number(width) + 40, height: Number(height) + 40 },
        deviceScaleFactor: Number(ratio),
    });
    const page = await context.newPage();
    const errors = [];
    page.on("console", (message) => {
        if (message.type() === "error") errors.push(message.text());
    });
    page.on("pageerror", (error) => errors.push(String(error)));
    await page.goto(url);
    await page.waitForFunction(() => window.drawn || window.failed, null, { timeout: 120000 });
    const failed = await page.evaluate(() => window.failed);
    if (failed || errors.length) {
        throw new Error(`the page failed: ${failed}\n${errors.join("\n")}`);
    }
    await page.locator("canvas").screenshot({ path: out });
} finally {
    await browser.close();
}
