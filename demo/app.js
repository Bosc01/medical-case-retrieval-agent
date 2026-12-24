"use strict";

const TOP = 5;
const OUTCOMES = {
  helped: { symbol: "▲", label: "Helped" },
  same: { symbol: "=", label: "No change" },
  hurt: { symbol: "▼", label: "Hurt" },
};

const byId = (id) => document.getElementById(id);
const select = byId("case-select");

let data;
let filter = "all";
let current; // the case on screen

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function setReportLink(link, pmid) {
  link.href = `https://pubmed.ncbi.nlm.nih.gov/${pmid}/`;
  link.textContent = data.titles[pmid];
}

function filteredCases() {
  return data.cases.filter((c) => filter === "all" || c.outcome === filter);
}

function scoreText(c) {
  return `${c.hits_before} of ${TOP} relevant before, ${c.hits_after} of ${TOP} after`;
}

function describeMove({ before, after }) {
  let text = `Rank ${before} before, ${after} after: `;
  if (after < before) text += `up ${before - after}`;
  else if (after > before) text += `down ${after - before}`;
  else text += "no move";
  if (before > TOP) text += ", new to the top five";
  if (after > TOP) text += ", left the top five";
  return text;
}

function resultItem(result, column) {
  const item = element("li", result.relevant ? "relevant" : "other");
  item.append(element("span", "rank", result[column]));

  const body = element("div", "result");
  const link = element("a");
  setReportLink(link, result.pmid);

  const label = element("p", "label");
  const mark = element("span", "mark", result.relevant ? "✓" : "○");
  mark.setAttribute("aria-hidden", "true");
  label.append(mark, element("strong", "", result.relevant ? "Relevant" : "Not counted as relevant"));
  if (result.relevant) label.append(`, shares ${result.shared.join("; ")}`);

  body.append(link, label, element("p", "move", describeMove(result)));
  body.append(element("p", "move", `PMID ${result.pmid}`));
  item.append(body);
  return item;
}

function renderColumn(column, hits) {
  const top = current.results
    .filter((r) => r[column] <= TOP)
    .sort((a, b) => a[column] - b[column]);
  byId(`${column}-list`).replaceChildren(...top.map((r) => resultItem(r, column)));
  byId(`${column}-hits`).textContent = `${hits} of ${TOP} relevant`;
}

function renderCase() {
  const { label, symbol } = OUTCOMES[current.outcome];
  setReportLink(byId("case-link"), current.qid);
  byId("case-pmid").textContent = current.qid;
  byId("case-descriptors").textContent = current.descriptors.join("; ");

  const mark = element("span", "mark", symbol);
  mark.setAttribute("aria-hidden", "true");
  const outcome = byId("outcome");
  outcome.className = `outcome ${current.outcome}`;
  outcome.replaceChildren(
    mark,
    element("strong", "", label),
    `: ${scoreText(current)}`
  );

  renderColumn("before", current.hits_before);
  renderColumn("after", current.hits_after);

  const cases = filteredCases();
  select.value = current.qid;
  byId("position").textContent = `${cases.indexOf(current) + 1} of ${cases.length}`;
}

function renderOptions() {
  select.replaceChildren(
    ...filteredCases().map((c) => {
      const score = `${OUTCOMES[c.outcome].label}, ${c.hits_before} to ${c.hits_after}`;
      return new Option(`${score}: ${data.titles[c.qid]}`, c.qid);
    })
  );
}

function announce() {
  byId("status").textContent =
    `${byId("notice").textContent} Case ${byId("position").textContent}. ` +
    `${data.titles[current.qid]} ${OUTCOMES[current.outcome].label}: ${scoreText(current)}.`;
}

function showCase(chosen, notice = "") {
  current = chosen;
  history.replaceState(null, "", `#${current.qid}`);
  byId("notice").textContent = notice;
  byId("notice").hidden = !notice;
  renderCase();
}

function setFilter(value) {
  filter = value;
  document.querySelector(`input[name="filter"][value="${value}"]`).checked = true;
  renderOptions();
}

// The hash holds the PMID of the source case. Without one, the page opens the
// first case in data/evalset.json. That order is a seeded shuffle, so the
// opening case is not picked for how good or bad it looks.
function showCaseFromHash() {
  const qid = location.hash.slice(1);
  const found = data.cases.find((c) => c.qid === qid);
  if (!found || (filter !== "all" && filter !== found.outcome)) setFilter("all");
  const notice =
    qid && !found
      ? `There is no saved case "${qid.slice(0, 40)}". Showing the first saved case instead.`
      : "";
  showCase(found || data.cases[0], notice);
}

function step(offset) {
  const cases = filteredCases();
  const next = cases.indexOf(current) + offset;
  showCase(cases[(next + cases.length) % cases.length]);
  announce();
}

function renderSummary() {
  for (const node of document.querySelectorAll("[data-value]")) {
    const name = node.dataset.value;
    const value = data.summary[name];
    node.textContent = /^p\d/.test(name) ? value.toFixed(4) : value;
  }
  for (const node of document.querySelectorAll("[data-count]")) {
    const name = node.dataset.count;
    node.textContent = data.cases.filter((c) => name === "all" || c.outcome === name).length;
  }
  byId("rarity").replaceChildren(
    ...data.rarity.map((row) => {
      const change = row.p5_after - row.p5_before;
      const sign = change < 0 ? "−" : "+";
      const header = element("th", "", row.max_df);
      header.scope = "row";
      const line = element("tr");
      line.append(
        header,
        element("td", "", row.cases),
        element("td", "", row.p5_before.toFixed(4)),
        element("td", "", row.p5_after.toFixed(4)),
        element("td", "", sign + Math.abs(change).toFixed(4))
      );
      return line;
    })
  );
}

async function start() {
  try {
    const response = await fetch("data.json");
    if (!response.ok) throw new Error(`data.json returned ${response.status}`);
    data = await response.json();
  } catch (error) {
    byId("loading").textContent =
      "The saved results could not be loaded. Reload the page to try again.";
    return;
  }

  renderSummary();
  setFilter("all");
  showCaseFromHash();
  byId("loading").hidden = true;
  byId("content").hidden = false;
  if (!byId("notice").hidden) announce();

  for (const input of document.querySelectorAll('input[name="filter"]')) {
    input.addEventListener("change", () => {
      setFilter(input.value);
      const cases = filteredCases();
      showCase(cases.includes(current) ? current : cases[0]);
      announce();
    });
  }
  select.addEventListener("change", () => {
    showCase(data.cases.find((c) => c.qid === select.value));
    announce();
  });
  byId("previous").addEventListener("click", () => step(-1));
  byId("next").addEventListener("click", () => step(1));
  window.addEventListener("hashchange", () => {
    showCaseFromHash();
    announce();
  });
}

start();
