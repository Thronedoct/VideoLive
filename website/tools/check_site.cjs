// Run with Node and Playwright against the offline preview or a local static server.
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {resolve} = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");

async function test(page, url) {
  const errors = [];
  page.on("pageerror", err => errors.push(err.message));
  page.on("response", response => {
    if (response.status() >= 400) errors.push(response.url());
  });
  await page.goto(url);
  const text = selector => page.locator(selector).innerText();
  const seeked = ms => page.waitForFunction(ms => {
    const video = document.querySelector("#player");
    return video.readyState >= 2 && !video.seeking && Math.abs(video.currentTime * 1000 - ms) < 10;
  }, ms);
  await seeked(6000);
  await page.click("#dataLink");
  assert.equal(new URL(page.url()).hash, "#dataset");
  assert.ok(await page.locator("#dataset").evaluate(el => Math.abs(el.getBoundingClientRect().top) < 2));
  const repo = await page.evaluate(() => window.projectRepository);
  for (const [id, suffix] of [["#codeLink", ""], ["#weightsLink", "/releases/tag/v0.1.0"],
                             ["#dataGuide", "/blob/main/docs/data.md"]]) {
    assert.equal(await page.isVisible(id), Boolean(repo));
    if (repo) assert.equal(await page.getAttribute(id, "href"), repo + suffix);
  }
  assert.equal(await page.locator(".authors span").count(), 10);
  assert.deepEqual(await page.locator(".authors span").filter({hasText: "✉"}).allTextContents(),
    ["Lingbei Meng3,✉"]);
  assert.equal(await text(".correspondence"), "✉ Corresponding author");
  assert.equal(await page.locator(".institutions span").count(), 3);
  assert.equal(await page.locator('meta[name="citation_author"]').count(), 10);
  assert.equal(await page.locator('meta[name="citation_author"][content="Lingbei Meng"]').count(), 1);
  assert.equal(await page.locator('.contacts a[href^="mailto:"]').count(), 2);
  const bib = await text("#bibtex");
  assert.ok(bib.includes("Lingbei Meng}") && !bib.includes("✉"));
  assert.match(bib, /^@inproceedings\{deng2027videolive,/);
  // Stub writes so the browser check never overwrites a developer's clipboard.
  await page.evaluate(() => Object.defineProperty(navigator, "clipboard", {
    value: {writeText: async s => { window.testCopy = s; }}
  }));
  await page.click("#copyBib");
  assert.equal(await page.evaluate(() => window.testCopy), bib + "\n");
  assert.equal(await text("#copyBib"), "Copied");
  await page.evaluate(() => { navigator.clipboard.writeText = null; });
  await page.click("#copyBib");
  assert.equal(await page.evaluate(() => window.getSelection().toString()), bib);
  for (const [filename, source] of [["videolive.bib", "videolive.bib"],
                                     ["VideoLive-results.csv", "results.csv"],
                                     ["VideoLive-provenance.json", "provenance.json"]]) {
    const file = page.waitForEvent("download");
    await page.click('a[download="' + filename + '"]');
    const download = await file;
    assert.equal(download.suggestedFilename(), filename);
    const bytes = readFileSync(await download.path());
    assert.deepEqual(bytes, readFileSync(resolve(__dirname, "../data", source)));
    if (filename === "videolive.bib") assert.equal(bytes.toString("utf8").trim(), bib);
  }
  await page.waitForSelector("#tableBody tr");
  for (const area of ["#tableHead", "#tableBody"]) {
    assert.equal(await page.locator(area + ' [data-key="interface"]').first()
      .evaluate(el => getComputedStyle(el).textAlign), "left");
  }
  assert.equal(await text("#sourceId"), "video_2984");
  assert.equal(await text("#reference"), "No annotated action");
  assert.match(await text(".answer:first-child"), /Held since 1.50/);
  assert.match(await text(".answer:last-child"), /REPAIR.*6.00/);
  assert.equal(await page.locator("#tableBody tr").count(), 31);
  assert.equal(await page.locator("#tableBody sup").count(), 2);
  for (const width of [1440, 768, 390, 320]) {
    await page.setViewportSize({width, height: 844});
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    assert.equal(await page.locator("#tableHead th:visible").count(), width <= 760 ? 4 : 10);
    if (width <= 760) {
      assert.ok(await page.evaluate(() => {
        const table = document.querySelector(".table-shell");
        return table.scrollWidth <= table.clientWidth;
      }));
    }
  }
  await page.click("#allColumns");
  assert.equal(await page.locator("#tableHead th:visible").count(), 10);
  await page.click('[data-key="decision"] button');
  await page.click("#allColumns");
  assert.equal(await page.getAttribute('[data-key="overall"]', "aria-sort"), "descending");
  await page.fill("#search", "MMDuet2");
  await page.click('[data-key="lcs"] button');
  assert.equal(await page.locator("#tableBody tr").count(), 2);
  assert.equal(await text("#tableBody tr:first-child th"), "MMDuet2 + SPOT");
  await page.selectOption("#interfaceFilter", "Causal-prefix");
  assert.equal(await page.locator("#tableBody tr").count(), 0);
  await page.selectOption("#recognitionSystem", {label: "StreamingVLM"});
  assert.ok(await page.isVisible("#recognitionEmpty"));
  await page.selectOption("#recognitionSystem", {index: 0});
  assert.match(await text("#recognitionKey"), /33.68%/);
  const cases = ["video_2984", "video_2418", "video_4154", "video_4606"];
  for (const [index, id] of cases.entries()) {
    await page.locator("#caseList button").nth(index).click();
    await seeked(0);
    assert.equal(await text("#sourceId"), id);
    for (const value of ["other", "pair"]) {
      await page.selectOption("#model", value);
      assert.equal(await page.locator(".answer").count(), 2);
      const button = page.locator("#eventList button").first();
      const ms = Number(await button.getAttribute("data-ms"));
      await button.click();
      await seeked(ms);
    }
  }
  await page.locator("[data-seek]").first().click();
  await seeked(5000);
  assert.equal(await text("#sourceId"), "video_2418");
  assert.match(await text("#guide"), /Both models miss/);
  const slider = page.locator("#repairTime");
  await slider.press("Home");
  for (let time = 3000; time <= 7500; time += 500) {
    assert.equal(await slider.inputValue(), String(time));
    assert.equal(await text("#timingCompletion"), time <= 4732 ? "Complete" : "Deadline missed");
    if (time === 4500) assert.equal(await text("#timingVat"), "70.2%");
    if (time === 5000) assert.equal(await text("#timingVat"), "63.4%");
    await slider.press("ArrowRight");
  }
  await page.click("#restart");
  await page.waitForFunction(() => !document.querySelector("#player").paused);
  assert.deepEqual(errors, []);
  console.log("Passed: authors, navigation, citation copy, fallback, 3 downloads, alignment, 4 sizes, 4 videos, both comparisons, sorting, filters, 10 repairs and playback.");
}

(async () => {
  const browser = await chromium.launch({channel: process.env.CHROME_CHANNEL});
  try {
    for (const target of process.argv.slice(2)) {
      const url = target.startsWith("http") ? target : pathToFileURL(resolve(target)).href;
      const page = await browser.newPage();
      page.setDefaultTimeout(8000);
      await test(page, url);
      await page.close();
    }
  } finally {
    await browser.close();
  }
})().catch(e => { console.error(e); process.exitCode = 1; });
