"use strict";

const byId = (id) => document.getElementById(id);
const player = byId("player");
const selector = byId("model");
const actionNames = {ANSWER:"ANSWER", REPAIR:"REPAIR", WAIT:"WAIT", DUPLICATE_ANSWER:"Repeat · display retained"};
const seconds = (ms) => (ms / 1000).toFixed(2) + " s";
let cases = [], selected, pendingSeek = null, mediaUrl, selectionNumber = 0;

function el(tag, text) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  return node;
}

async function data(name) {
  if (window.embeddedData) return window.embeddedData[name];
  const response = await fetch("data/" + name + ".json");
  if (!response.ok) throw new Error("Cannot load " + name);
  return response.json();
}

let rows = [];

function updateState() {
  if (!selected) return;
  const ms = Math.min(selected.duration_ms, Math.round(player.currentTime * 1000));
  const ref = selected.references.find(r => ms >= r.from_ms && (r.until_ms === null || ms < r.until_ms));
  byId("reference").textContent = ref ? ref.text : ms < selected.references[0].from_ms ?
    "Before reference onset" : "Between supported intervals";
  byId("clock").textContent = seconds(ms);
  for (const row of rows) {
    let last, published;
    for (const event of row.events) {
      if (event.ms > ms) break;
      last = event;
      if (event.published) published = event;
    }
    const answer = published ? published.answer : "Unpublished";
    if (row.answer.textContent !== answer) {
      row.answer.textContent = answer;
      row.answer.classList.remove("expanded");
      row.more.hidden = answer.length <= 90;
      row.more.textContent = "Full answer";
      row.more.setAttribute("aria-expanded", "false");
    }
    row.status.textContent = last ? (actionNames[last.action] || last.action) + " · " + seconds(last.ms) :
      (row.base ? "No publication" : "Awaiting first decision");
    if (row.base && last && ms > last.ms) row.status.textContent = "Held since " + seconds(last.ms);
    for (const button of row.buttons) {
      button.setAttribute("aria-current", String(Boolean(published && Number(button.dataset.ms) === published.ms)));
    }
  }
}

function seek(time) {
  player.pause();
  if (player.readyState < 1) {
    pendingSeek = time;
  } else {
    player.currentTime = Math.min(time, player.duration);
    updateState();
  }
}

function displayRow(name) {
  const events = selected.traces[name];
  const card = el("div"), heading = el("div"), status = el("span"), answer = el("p");
  const more = el("button", "Full answer");
  card.className = "answer";
  heading.className = "answer-heading";
  heading.append(el("strong", name), status);
  more.type = "button";
  more.hidden = true;
  more.addEventListener("click", () => {
    const expanded = answer.classList.toggle("expanded");
    more.setAttribute("aria-expanded", String(expanded));
    more.textContent = expanded ? "Show less" : "Full answer";
  });
  card.append(heading, answer, more);
  byId("displays").append(card);

  const list = el("div"), buttons = [];
  list.className = "event-row";
  list.append(el("b", name));
  for (const event of events.filter(e => e.published)) {
    const button = el("button", event.action + " · " + seconds(event.ms));
    button.type = "button";
    button.title = event.answer;
    button.dataset.ms = event.ms;
    button.setAttribute("aria-label", name + ", " + button.textContent + ", " + event.answer);
    button.addEventListener("click", () => seek(event.ms / 1000));
    buttons.push(button);
    list.append(button);
  }
  if (!buttons.length) list.append(el("span", "No publications in this episode."));
  byId("eventList").append(list);
  return {events, answer, more, status, buttons, base: name === "MMDuet2"};
}

function buildTimeline() {
  byId("eventList").replaceChildren();
  byId("displays").replaceChildren();
  const pair = selector.value === "pair";
  rows = (pair ? ["MMDuet2", "MMDuet2 + SPOT"] : ["MiniCPM-o", "Qwen3.6-27B"]).map(displayRow);
  const guide = byId("guide");
  guide.replaceChildren();
  if (pair) {
    const [base, spot] = [selected.scores["MMDuet2"], selected.scores["MMDuet2 + SPOT"]];
    const caption = {
      Withdrawal: "Mixing stops at 5.14 s. The base model keeps its original answer. SPOT updates the display at 6.00 s.",
      Replacement: "Both models miss the opening action. Even a correct display later cannot complete this lifecycle.",
      Retention: "The writer keeps writing. SPOT maintains its answer through the end of the clip.",
      Formation: "Stacking begins at 2.10 s. Neither model completes this lifecycle."
    };
    guide.append(el("strong", caption[selected.lifecycle]), " Valid Answer Time for this clip is " +
      base.vat.toFixed(2) + "% with MMDuet2 and " + spot.vat.toFixed(2) + "% with SPOT.");
  } else {
    guide.textContent = "Compare the same video and reference with the two original recorded streams. Choose a publication to see the display at that instant.";
  }
  updateState();
}

async function loadCase(index, initialTime = 0) {
  const version = ++selectionNumber;
  selected = cases[index];
  player.pause();
  player.poster = selected.poster;
  player.removeAttribute("src");
  player.load();
  if (mediaUrl) URL.revokeObjectURL(mediaUrl);
  mediaUrl = null;
  pendingSeek = initialTime;
  byId("restart").disabled = true;
  byId("caseTitle").textContent = selected.title;
  byId("sourceId").textContent = selected.source_video;
  byId("question").textContent = selected.question;
  [...byId("caseList").children].forEach((button, i) => button.setAttribute("aria-pressed", String(i === index)));
  buildTimeline();
  try {
    // A complete local Blob makes seeking work on simple static servers without byte-range support.
    if (selected.video.startsWith("data:")) {
      player.src = selected.video;
    } else {
      const response = await fetch(selected.video);
      if (!response.ok) throw new Error("Media unavailable");
      const media = await response.blob();
      if (version !== selectionNumber) return;
      mediaUrl = URL.createObjectURL(media);
      player.src = mediaUrl;
    }
    player.load();
  } catch {
    if (version === selectionNumber) byId("caseTitle").textContent = selected.title + " · Could not load video";
  }
}

async function initReplay() {
  cases = await data("cases");
  const scoringClip = cases.find((example) => example.source_video === "video_2418");
  if (scoringClip) initTimingExample(scoringClip);
  cases.forEach((example, index) => {
    const button = el("button");
    const title = el("strong", example.lifecycle);
    button.title = example.title;
    button.type = "button";
    button.append(title);
    button.addEventListener("click", () => loadCase(index));
    byId("caseList").append(button);
  });
  byId("restart").addEventListener("click", async () => {
    seek(0);
    try { await player.play(); } catch { player.controls = true; }
  });
  player.addEventListener("loadedmetadata", () => {
    byId("restart").disabled = false;
    if (pendingSeek !== null) {
      const time = pendingSeek;
      pendingSeek = null;
      seek(time);
    }
    updateState();
  });
  for (const type of ["timeupdate", "seeked", "seeking", "ended"]) player.addEventListener(type, updateState);
  selector.addEventListener("change", buildTimeline);
  for (const link of document.querySelectorAll("[data-seek]")) {
    link.addEventListener("click", () => {
      const time = Number(link.dataset.seek);
      selector.value = "pair";
      if (selected !== scoringClip) loadCase(cases.indexOf(scoringClip), time);
      else { buildTimeline(); seek(time); }
    });
  }
  loadCase(0, 6);
}

function initTimingExample(example) {
  const [first, updated] = example.references;
  const duration = example.duration_ms;
  const firstAnswer = 500, step = 500, deadline = updated.from_ms + 2000;
  const supportedTime = first.until_ms - first.from_ms + duration - updated.from_ms;
  const slider = byId("repairTime");
  slider.min = Math.ceil(updated.from_ms / step) * step;
  slider.max = Math.floor(duration / step) * step;
  slider.value = Math.floor(deadline / step) * step;
  byId("firstRepair").textContent = seconds(Number(slider.min));
  byId("lastRepair").textContent = seconds(Number(slider.max));
  byId("episodeEnd").textContent = seconds(duration);
  byId("timingControls").style.setProperty("--deadline-position", (100 * deadline / duration) + "%");

  function segment(activity, start, end) {
    const mark = el("span");
    mark.className = activity;
    mark.style.left = (100 * start / duration) + "%";
    mark.style.width = (100 * (end - start) / duration) + "%";
    return mark;
  }
  byId("referenceTrack").replaceChildren(segment("opening", first.from_ms, first.until_ms),
                                         segment("pouring", updated.from_ms, duration));
  function render() {
    const repair = Number(slider.value);
    const stepScore = example.timing.find(entry => entry.ms === repair);
    const correctTime = stepScore.vat * supportedTime / 100;
    byId("displayTrack").replaceChildren(segment("opening", firstAnswer, repair),
                                         segment("pouring", repair, duration));
    byId("repairValue").textContent = seconds(repair);
    slider.setAttribute("aria-valuetext", seconds(repair));
    byId("timingCompletion").textContent = stepScore.complete ? "Complete" : "Deadline missed";
    byId("timingVat").textContent = stepScore.vat.toFixed(1) + "%";
    byId("timingDuration").textContent = seconds(correctTime) + " correct out of " + seconds(supportedTime);
  }
  slider.addEventListener("input", render);
  render();
  byId("timingControls").hidden = false;
}

function initRecognition() {
  const selector = byId("recognitionSystem");
  const bar = byId("recognitionBar"), key = byId("recognitionKey"), empty = byId("recognitionEmpty");
  function render() {
    const counts = selector.selectedOptions[0].dataset;
    const total = Number(counts.correct) + Number(counts.incorrect) + Number(counts.unpublished);
    byId("recognitionCount").textContent = total + " recognized cases";
    bar.hidden = key.hidden = total === 0;
    empty.hidden = total > 0;
    if (total === 0) {
      empty.textContent = "No post-change probe identified the updated reference for this interface.";
      return;
    }
    for (const status of ["correct", "incorrect", "unpublished"]) {
      const count = Number(counts[status]), pct = 100 * count / total;
      bar.querySelector("." + status).style.width = pct + "%";
      const label = key.querySelector("." + status + " dd");
      label.replaceChildren(el("strong", pct.toFixed(2) + "%"), el("span", count === 1 ? "1 case" : count + " cases"));
    }
  }
  selector.addEventListener("change", render);
  render();
  selector.disabled = false;
  byId("recognitionReadout").hidden = false;
}

const columns = {system:"System", overall:"Overall", lcs:"LCS", vat:"VAT", interface:"Interface",
  initial_answer:"Initial answer", stability:"Stability", adaptivity:"Adaptivity",
  understanding:"Understanding", decision:"Decision"};

async function initResults() {
  const results = await data("results");
  let sortKey = "overall", direction = -1;
  const head = el("tr");
  function render() {
    const group = byId("interfaceFilter").value;
    const query = byId("search").value.trim().toLowerCase();
    const visible = results.filter((r) => (!group || r.interface === group) && r.system.toLowerCase().includes(query));
    visible.sort((a,b) => {
      const left = a[sortKey], right = b[sortKey];
      const diff = typeof left === "number" ? left - right : left.localeCompare(right);
      return diff * direction || a.system.localeCompare(b.system);
    });
    const body = byId("tableBody");
    body.replaceChildren();
    for (const result of visible) {
      const tr = el("tr");
      tr.dataset.kind = result.system === "Human" ? "human" : result.system.includes("SPOT") ? "spot" : "model";
      Object.keys(columns).forEach((key) => {
        const value = result[key];
        const cell = el(key === "system" ? "th" : "td", typeof value === "number" ? value.toFixed(2) : value);
        cell.dataset.key = key;
        if (key === "system") {
          cell.scope = "row";
          if (result.system.endsWith("Omni-Flash-Realtime")) {
            cell.append(el("sup", " †"));
            cell.setAttribute("aria-describedby", "coverageNote");
          }
        }
        if (key === sortKey) cell.classList.add("sorted");
        tr.append(cell);
      });
      body.append(tr);
    }
    for (const th of head.children) {
      if (th.dataset.key === sortKey) th.setAttribute("aria-sort", direction === 1 ? "ascending" : "descending");
      else th.removeAttribute("aria-sort");
    }
    byId("rowCount").textContent = visible.length + " of " + results.length + " rows · Sorted by " + columns[sortKey].toLowerCase() +
      (direction === 1 ? " ascending." : " descending.");
  }
  for (const [key, title] of Object.entries(columns)) {
    const th = el("th"), button = el("button", title);
    th.scope = "col";
    button.setAttribute("aria-label", title);
    th.dataset.key = key;
    button.type = "button";
    button.addEventListener("click", () => {
      direction = key === sortKey ? -direction : (typeof results[0][key] === "number" ? -1 : 1);
      sortKey = key;
      render();
    });
    th.append(button);
    head.append(th);
  }
  byId("tableHead").append(head);
  const toggle = byId("allColumns");
  const narrow = matchMedia("(max-width: 760px)");
  function resetHiddenSort() {
    if (narrow.matches && !byId("scores").classList.contains("expanded") &&
        Object.keys(columns).indexOf(sortKey) >= 4) {
      sortKey = "overall";
      direction = -1;
      render();
    }
  }
  narrow.addEventListener("change", resetHiddenSort);
  toggle.addEventListener("click", () => {
    const expanded = byId("scores").classList.toggle("expanded");
    toggle.setAttribute("aria-expanded", String(expanded));
    toggle.textContent = expanded ? "Key metrics only" : "Show all metrics";
    resetHiddenSort();
  });
  byId("search").addEventListener("input", render);
  byId("interfaceFilter").addEventListener("change", render);
  render();
}

const copyBib = byId("copyBib");
let resetCopy;
copyBib.addEventListener("click", async () => {
  clearTimeout(resetCopy);
  const citation = byId("bibtex");
  try {
    await navigator.clipboard.writeText(citation.textContent + "\n");
    copyBib.textContent = "Copied";
  } catch {
    // Local files and browsers with restricted clipboard access still allow manual copying.
    const range = document.createRange();
    range.selectNodeContents(citation);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    copyBib.textContent = "Selected · copy manually";
  }
  resetCopy = setTimeout(() => { copyBib.textContent = "Copy BibTeX"; }, 3500);
});

if (window.projectRepository) {
  for (const [id, path] of [["codeLink", ""], ["weightsLink", "/releases/tag/v0.1.0"], ["dataGuide", "/blob/main/docs/data.md"]]) {
    byId(id).href = window.projectRepository + path;
    byId(id).hidden = false;
  }
}
initReplay().catch(() => { byId("caseTitle").textContent = "Replay data could not load. Reload the page to try again."; });
initResults().catch(() => { byId("rowCount").textContent = "Table data could not load. Download the CSV for all scores."; });
initRecognition();
