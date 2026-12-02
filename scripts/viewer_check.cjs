// Run against a local research viewer with Playwright installed.
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const {chromium} = require(process.env.P3_PLAYWRIGHT || "playwright");

(async () => {
  const browser = await chromium.launch({headless:true, args:["--disable-gpu"]});
  try {
    const page = await browser.newPage({viewport:{width:1280,height:900}});
    const errors = [];
    page.on("pageerror", error => errors.push(String(error)));
    await page.goto(process.argv[2] || "http://127.0.0.1:8765");
    await page.getByRole("button", {name:"Search", exact:true}).waitFor();
    await page.locator(".item button").first().waitFor();
    await page.locator("#q").fill("someone waving their arms");
    await page.getByLabel("Development failures").check();
    await page.getByRole("button", {name:"Search", exact:true}).click();
    await page.waitForFunction(() => !document.querySelector("#status").textContent.includes("Searching"));
    const clips = await page.locator(".item button").count();
    assert(clips > 0 && clips < 48);
    await page.waitForFunction(() => document.querySelector("video").readyState >= 2);
    const duration = await page.locator("video").evaluate(v => v.duration);
    assert(duration > 0);
    await page.locator("video").evaluate(async v => {v.muted=true; await v.play();});
    await page.waitForFunction(() => document.querySelector("video").currentTime > 0.25);
    await page.locator("video").evaluate(v => v.pause());
    await page.locator(".item input").first().check();
    await page.getByRole("button", {name:"Export selected clips"}).click();
    await page.waitForFunction(() => document.querySelector("#status").textContent.startsWith("Exported 1"));
    await fs.mkdir("work/browser", {recursive:true});
    await page.screenshot({path:"work/browser/query.png"});
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({matched_clips:clips, decoded_video_seconds:duration,
                                export:await page.locator("#status").textContent(), errors}, null, 2));
  } finally {
    await browser.close();
  }
})().catch(error => {console.error(error); process.exitCode = 1;});
