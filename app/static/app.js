// Front end: ask, upload (bulk, drag & drop), show answer + evidence side by side, session export.
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

async function loadStats() {
  const s = await (await fetch("/api/stats")).json();
  $("stats").innerHTML = `<b>${s.text}</b> text chunks · <b>${s.tables}</b> tables · <b>${s.images}</b> images` +
    ` (${s.captioned} captioned) · LLM <b>${esc(s.model)}</b>`;
}

async function loadSession() {
  const s = await (await fetch("/api/session")).json();
  const m = s.summary;
  $("sessInfo").textContent = m.questions
    ? `${m.questions} question${m.questions > 1 ? "s" : ""}, avg ${m.avg_text_pct}% text / ${m.avg_visual_pct}% visual`
    : "0 questions";
}

// markdown table (as produced by parsing.py) -> HTML table
function mdTable(md) {
  const rows = md.trim().split("\n").filter((l) => !/^\|(-+\|)+$/.test(l.trim()));
  const cells = (l) => l.trim().replace(/^\||\|$/g, "").split("|").map((c) => esc(c.trim()));
  const [head, ...body] = rows;
  return `<table><tr>${cells(head).map((c) => `<th>${c}</th>`).join("")}</tr>` +
    body.map((r) => `<tr>${cells(r).map((c) => `<td>${c}</td>`).join("")}</tr>`).join("") + "</table>";
}

function hitMeta(h, cited) {
  const where = h.page ? `${esc(h.source)} · p.${h.page}` : esc(h.source);
  const score = h.modality === "image"
    ? `score ${h.score.toFixed(3)} <span title="CLIP image score + caption text score">(CLIP ${h.clip_score.toFixed(3)} + caption ${h.caption_score.toFixed(3)})</span>`
    : `cosine ${h.score.toFixed(3)}`;
  return `<div class="meta"><span class="label">[${h.label}]</span><span class="tag ${h.modality}">${h.modality}</span>` +
    `<span>${where}</span>${cited ? '<span class="cited">cited</span>' : ""}<span class="score">${score}</span></div>`;
}

function renderEvidence(hits, cited) {
  const textHits = hits.filter((h) => h.modality !== "image");
  const imgHits = hits.filter((h) => h.modality === "image");
  let html = "";
  for (const h of textHits) {
    const body = h.modality === "table" ? mdTable(h.content) : `<div class="excerpt">${esc(h.content)}</div>`;
    html += `<div class="card hit" id="hit-${h.label}">${hitMeta(h, cited.includes(h.label))}${body}</div>`;
  }
  if (imgHits.length) {
    html += `<div class="imgs">` + imgHits.map((h) =>
      `<div class="card hit" id="hit-${h.label}">${hitMeta(h, cited.includes(h.label))}` +
      `<img src="${h.image_url}" alt="${esc(h.caption || h.content)}" loading="lazy" data-cap="${esc(h.caption || h.content)}">` +
      `<div class="cap">${esc(h.caption || h.content)}</div></div>`).join("") + `</div>`;
  }
  $("evidence").innerHTML = html || `<div class="card empty">Nothing retrieved.</div>`;
}

function renderAnswer(text) {
  // light markdown (**bold**, bullets) + clickable citation chips
  let h = esc(text).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/^\s*[*-] /gm, "• ");
  h = h.replace(/\[([TI]\d+)\]/g, `<span class="cite" data-ref="$1">$1</span>`);
  $("answer").className = "card";
  $("answer").innerHTML = h;
}

$("answer").addEventListener("click", (e) => {
  const ref = e.target.dataset?.ref;
  const el = ref && $(`hit-${ref}`);
  if (!el) return;
  el.scrollIntoView({ behavior: "smooth", block: "center" });
  el.classList.add("flash");
  setTimeout(() => el.classList.remove("flash"), 1200);
});

$("evidence").addEventListener("click", (e) => {
  if (e.target.tagName !== "IMG") return;
  $("viewerImg").src = e.target.src;
  $("viewerCap").textContent = e.target.dataset.cap;
  $("viewer").showModal();
});

$("ask").addEventListener("submit", async (e) => {
  e.preventDefault();
  const query = $("q").value.trim();
  if (!query) return;
  const modality = document.querySelector("input[name=mod]:checked").value;
  $("askBtn").disabled = true;
  $("answer").className = "card empty";
  $("answer").innerHTML = `<span class="spinner"></span>Retrieving evidence and asking the LLM…`;
  $("attr").hidden = true;
  $("timing").textContent = "";
  try {
    const r = await fetch("/api/query", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, modality }) });
    if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
    const d = await r.json();
    renderAnswer(d.answer);
    renderEvidence(d.hits, d.cited);
    const a = d.attribution;
    $("barText").style.width = a.text_pct + "%";
    $("barVis").style.width = a.visual_pct + "%";
    $("attrLabel").textContent = `Modality attribution (${a.basis} sources): ${a.text_pct}% text · ${a.visual_pct}% visual`;
    $("attr").hidden = false;
    $("timing").textContent = `retrieval ${d.timing.retrieval_s}s · total ${d.timing.total_s}s`;
    loadSession();
  } catch (err) {
    $("answer").textContent = "Error: " + err.message;
  } finally {
    $("askBtn").disabled = false;
  }
});

async function upload(fileList) {
  if (!fileList.length) return;
  const fd = new FormData();
  for (const f of fileList) fd.append("files", f);
  $("upStatus").innerHTML = `<span class="spinner"></span>Indexing ${fileList.length} file(s)… (images are captioned by the LLM, this can take a minute)`;
  try {
    const r = await fetch("/api/upload", { method: "POST", body: fd });
    const d = await r.json();
    $("upStatus").innerHTML = d.files.map((f) => f.error
      ? `✗ ${esc(f.file)}: ${esc(f.error)}`
      : f.skipped ? `– ${esc(f.file)}: ${esc(f.skipped)}`
      : `✓ ${esc(f.file)}: ${f.text} text, ${f.table} tables, ${f.image} images`).join("<br>") + ` <br>(${d.seconds}s)`;
    loadStats();
  } catch (err) {
    $("upStatus").textContent = "Upload failed: " + err.message;
  }
}

$("files").addEventListener("change", (e) => upload(e.target.files));
const drop = $("drop");
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => upload(e.dataTransfer.files));

$("clearSess").addEventListener("click", async () => { await fetch("/api/session", { method: "DELETE" }); loadSession(); });

loadStats();
loadSession();
