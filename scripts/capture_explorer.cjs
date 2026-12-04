// Capture the actual local explorer without requesting research video bytes.
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");
const { chromium } = require(process.env.P3_PLAYWRIGHT || "playwright");

const origin = new URL(process.argv[2] || "http://127.0.0.1:8765");
const output = path.resolve(__dirname, "../docs/demo/assets");
const clip = "person01_handwaving_d4_0356_0490";

async function capture() {
  assert.equal(origin.hostname, "127.0.0.1");
  await fs.mkdir(output, { recursive: true });
  const browser = await chromium.launch({ headless: true });
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 950 } });
    const errors = [];
    page.on("pageerror", (error) => errors.push(String(error)));
    await page.route("**/*", (route) => {
      const request = route.request();
      const url = new URL(request.url());
      const allowed = url.origin === origin.origin &&
        ["/", "/api/config", "/api/search", "/api/export"].includes(url.pathname);
      return allowed && request.resourceType() !== "media" ? route.continue() : route.abort();
    });
    await page.goto(origin.href);
    await page.locator(".item").first().waitFor();
    await page.evaluate(() => {
      const video = document.getElementById("player");
      video.hidden = true;
      video.style.display = "none";
      const notice = document.createElement("p");
      notice.textContent = "Source playback is available in the local explorer.";
      notice.style.cssText = "padding:1rem;margin:0 0 1.25rem;background:#25372c;border-radius:6px";
      video.after(notice);
    });
    await page.getByLabel("Semantic query").fill("someone waving their arms");
    await page.getByLabel("Split").selectOption("dev");
    const runSearch = async () => {
      await Promise.all([
        page.waitForResponse((response) => response.url().includes("/api/search?") && response.ok()),
        page.getByRole("button", { name: "Search", exact: true }).click(),
      ]);
      await page.waitForFunction(() => document.getElementById("status").textContent.startsWith("Showing"));
    };
    await runSearch();
    const hit = page.locator(".item").filter({ has: page.getByLabel(`Select ${clip}`, { exact: true }) });
    assert.equal(await page.locator(".item").nth(3).locator("input").getAttribute("aria-label"), `Select ${clip}`);
    await hit.getByRole("button").click();
    await page.screenshot({ path: path.join(output, "explorer-search.png") });

    await page.getByLabel("Development failures").check();
    await runSearch();
    await hit.getByRole("button").click();
    await hit.getByRole("checkbox").check();
    await page.getByRole("button", { name: "Export selected clips" }).click();
    await page.waitForFunction(() => document.getElementById("status").textContent.startsWith("Exported 1 clip"));
    await page.screenshot({ path: path.join(output, "explorer-export.png") });
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

capture().catch((error) => { console.error(error); process.exitCode = 1; });
