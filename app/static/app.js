/* Spectra front-end: upload, poll, render report. No build step. */
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (t) => { t = Math.max(0, Math.round(t)); const m = Math.floor(t / 60), s = t % 60; return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`; };
const pct = (x) => `${Math.round((x || 0) * 100)}%`;

let file = null, report = null, mediaUrl = null, charts = [], currentJob = null, fromFile = false;
let names = {}, spkFilter = null;
const SPK_COLORS = ["#4f46e5", "#0f9d8a", "#e36b2c", "#c2417d", "#2b8fd6", "#8a6d1f", "#6b4fd8", "#3f8a3a"];
const spkColor = (id) => { const i = (report?.overall?.speakers || []).findIndex((s) => s.id === id); return SPK_COLORS[(i < 0 ? 0 : i) % SPK_COLORS.length]; };
const spkName = (id) => names[id] || id;
const who = (id) => id ? `<span class="who" style="--spk:${spkColor(id)}"><span class="dot"></span>${esc(spkName(id))}</span>` : "";

/* ------------------------------------------------------------ upload UI */
const drop = $("#drop"), input = $("#file");
function pick(f) {
  if (!f) return;
  file = f;
  $("#drop-text").innerHTML = `<strong>${esc(f.name)}</strong> · ${(f.size / 1048576).toFixed(1)} MB`;
  $("#go").disabled = false;
}
input.addEventListener("change", () => pick(input.files[0]));
drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") input.click(); });
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => pick(e.dataTransfer.files[0]));

const mode = () => document.querySelector("input[name=mode]:checked").value;
// remember the last language picked on this device (Urdu by default)
try { const saved = localStorage.getItem("spectra-lang"); if (saved && $("#lang").querySelector(`option[value="${saved}"]`)) $("#lang").value = saved; } catch {}
$("#lang").addEventListener("change", () => { try { localStorage.setItem("spectra-lang", $("#lang").value); } catch {} });
function show(id) {
  ["#upload", "#progress", "#error", "#results"].forEach((s) => ($(s).hidden = s !== id));
  $("#history").hidden = id !== "#upload" || !$("#history-list").children.length;
}
function setProgress(f, stage) { $("#bar-fill").style.width = pct(f); $("#pct").textContent = pct(f); $("#stage").textContent = stage; }
function fail(msg, title = "Analysis failed.") {
  show("#error");
  $("#error").innerHTML = `<strong>${esc(title)}</strong> ${esc(msg)} <p><button class="btn" id="err-back">Back</button></p>`;
  $("#err-back").addEventListener("click", goHome);
}

$("#go").addEventListener("click", () => {
  if (!file) return;
  show("#progress"); setProgress(0, "Uploading…");
  const fd = new FormData(); fd.append("file", file); fd.append("mode", mode()); fd.append("num_speakers", $("#spk").value); fd.append("language", $("#lang").value);
  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/api/analyze");
  xhr.upload.onprogress = (e) => e.lengthComputable && setProgress(0.05 * e.loaded / e.total, `Uploading… ${pct(e.loaded / e.total)}`);
  xhr.onload = () => {
    let data = {}; try { data = JSON.parse(xhr.responseText); } catch {}
    if (xhr.status >= 300) return fail(data.detail || xhr.statusText);
    mediaUrl = URL.createObjectURL(file);
    poll(data.job_id);
  };
  xhr.onerror = () => fail("Network error while uploading.");
  xhr.send(fd);
});

async function poll(id) {
  try {
    currentJob = id; fromFile = false;
    if (location.hash !== `#job=${id}`) history.replaceState(null, "", `#job=${id}`);
    const r = await fetch(`/api/jobs/${id}`); const j = await r.json();
    if (!r.ok) return fail(j.detail || "Job not found");
    setProgress(0.05 + 0.95 * j.progress, j.stage);
    if (j.status === "done") {
      if (!mediaUrl) mediaUrl = `/api/jobs/${id}/media`;
      return render(j.result);
    }
    if (j.status === "error") return fail(j.error);
    setTimeout(() => poll(id), 1500);
  } catch (e) { setTimeout(() => poll(id), 3000); }
}

$("#go-text").addEventListener("click", async () => {
  const text = $("#text-in").value.trim(); if (!text) return;
  show("#progress"); setProgress(0.3, "Running text models…");
  try {
    const r = await fetch("/api/analyze-text", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text, mode: mode() }) });
    const j = await r.json(); if (!r.ok) return fail(j.detail || r.statusText);
    mediaUrl = null; fromFile = false; render(j);
  } catch (e) { fail(e.message); }
});

$("#again").addEventListener("click", goHome);

/* --------------------------------------------------------- saved reports */
function looksLikeReport(r) {
  return r && typeof r === "object" && r.meta && typeof r.meta === "object" && r.overall && typeof r.overall === "object"
    && Array.isArray(r.segments) && "risk_score" in r.overall;
}

$("#report-file").addEventListener("change", async (e) => {
  const f = e.target.files[0]; e.target.value = ""; if (!f) return;
  if (f.size > 50 * 1024 * 1024) return fail("That file is too large to be a Spectra report.", "Couldn’t open that report.");
  let r;
  try { r = JSON.parse(await f.text()); } catch { return fail("That file isn't valid JSON. Choose a report downloaded with “Download JSON report”.", "Couldn’t open that report."); }
  if (!looksLikeReport(r)) return fail("That JSON file isn't a Spectra report. Choose a file downloaded with “Download JSON report”.", "Couldn’t open that report.");
  currentJob = null; history.replaceState(null, "", location.pathname);
  if (mediaUrl && mediaUrl.startsWith("blob:")) URL.revokeObjectURL(mediaUrl);
  mediaUrl = null; names = {}; spkFilter = null;
  fromFile = true;
  try { render(r); } catch (err) { console.error(err); fail("This report couldn't be displayed. It may be from an older version of Spectra.", "Couldn’t open that report."); }
});

$("#attach-file").addEventListener("change", (e) => {
  const f = e.target.files[0]; e.target.value = ""; if (!f || !report) return;
  if (mediaUrl && mediaUrl.startsWith("blob:")) URL.revokeObjectURL(mediaUrl);
  mediaUrl = URL.createObjectURL(f);
  const p = $("#player"); p.src = mediaUrl; p.hidden = false; $("#attach").hidden = true;
  p.classList.toggle("audio-only", !report.meta.modalities?.face);
});

/* --------------------------------------------------------------- history */
function goHome() {
  history.replaceState(null, "", location.pathname);
  report = null; file = null; currentJob = null; input.value = "";
  $("#drop-text").innerHTML = "<strong>Choose a video</strong> or drag it here"; $("#go").disabled = true;
  const p = $("#player"); p.pause(); p.removeAttribute("src"); p.load();
  if (mediaUrl && mediaUrl.startsWith("blob:")) URL.revokeObjectURL(mediaUrl);
  mediaUrl = null; $(".media-card").hidden = false;
  show("#upload"); loadHistory(); window.scrollTo({ top: 0 });
}

function openJob(id) {
  mediaUrl = `/api/jobs/${id}/media`;
  show("#progress"); setProgress(0.05, "Opening saved analysis…");
  poll(id);
}

async function loadHistory() {
  try {
    const r = await fetch("/api/jobs"); if (!r.ok) return;
    const jobs = (await r.json()).jobs || [];
    $("#history-list").innerHTML = jobs.map((j) => {
      const when = j.created ? new Date(j.created * 1000).toLocaleString() : "";
      const right = j.status === "done" ? `<span class="pill ${esc(j.risk_level || "none")}">${j.risk_score ?? "–"}</span>`
        : j.status === "error" ? `<span class="muted small">failed</span>` : `<span class="muted small">${pct(j.progress || 0)}</span>`;
      return `<button class="hist" data-id="${esc(j.id)}"><span><span class="name">${esc(j.filename || j.id)}</span><br><span class="muted small">${esc(when)}${j.duration ? " · " + fmt(j.duration) : ""}</span></span>${right}</button>`;
    }).join("");
    $("#history-list").querySelectorAll(".hist").forEach((b) => b.addEventListener("click", () => openJob(b.dataset.id)));
    $("#history").hidden = !$("#upload").hidden ? !jobs.length : true;
  } catch {}
}

// open a job from the link (#job=…) so a refresh or the Back button never loses a report
const linked = (location.hash.match(/^#job=([0-9a-f]{12})$/) || [])[1];
if (linked) openJob(linked); else loadHistory();
window.addEventListener("hashchange", () => {
  const id = (location.hash.match(/^#job=([0-9a-f]{12})$/) || [])[1];
  if (id && id !== currentJob) openJob(id);
});
$("#dl").addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = (report.meta.filename || "text").replace(/\.[^.]+$/, "") + "-sentiment-report.json"; a.click();
});

/* --------------------------------------------------------------- render */
function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
function seek(t) { const p = $("#player"); if (!mediaUrl) return; p.currentTime = t; p.play().catch(() => {}); $("#evidence").open && $("#evidence").close(); }

function render(r, keep = false) {
  report = r; show("#results");
  if (!keep) window.scrollTo({ top: 0 });
  const o = r.overall, m = r.meta;
  const player = $("#player");
  if (mediaUrl) {
    if (!keep) { player.src = mediaUrl; player.hidden = false; }
    player.classList.toggle("audio-only", !m.modalities?.face);
    $("#attach").hidden = true;
  } else if (fromFile && r.segments?.length) {
    // report opened from a JSON file: keep the card so the original video can be attached
    player.hidden = true; player.removeAttribute("src"); $("#attach").hidden = false;
    player.closest(".media-card").hidden = false;
  } else player.closest(".media-card").hidden = true;

  const metaBits = [m.filename && `<span>${esc(m.filename)}</span>`, m.duration && `<span>${fmt(m.duration)}</span>`,
    m.language && `<span>Language: ${esc(m.language)}${m.language_source === "chosen" ? " (chosen)" : ""}${m.translated ? " → English" : ""}</span>`,
    m.whisper_model && `<span>Whisper: ${esc(m.whisper_model)}</span>`,
    `<span>Mode: ${esc(m.mode)}</span>`,
    (o.speakers || []).length && `<span>Speakers: ${o.speakers.length}</span>`, m.processing_seconds && `<span>Processed in ${m.processing_seconds}s</span>`,
    m.modalities && `<span>Modalities: ${Object.entries(m.modalities).filter(([, v]) => v).map(([k]) => k).join(", ")}</span>`];
  $("#meta").innerHTML = metaBits.filter(Boolean).join("");

  $("#risk-num").textContent = o.risk_score;
  $("#risk-level").textContent = o.risk_level; $("#risk-level").className = `pill ${o.risk_level}`;
  $("#summary").textContent = o.summary;
  $("#flags").innerHTML = (o.flags || []).map((f) => `<span class="chip" data-cat="${f.id}"><b>${esc(f.label)}</b> · ${f.peak.toFixed(2)}</span>`).join("");
  $("#flags").querySelectorAll(".chip").forEach((c) => c.addEventListener("click", () => openEvidence(c.dataset.cat)));

  if (!keep) { names = {}; spkFilter = null; }
  renderSpeakers(o.speakers || []);
  renderGroups(o.categories || []);
  charts.forEach((c) => c.destroy()); charts = [];
  if (window.Chart && r.segments.length) renderCharts(r);
  renderDelivery(o);
  renderTranscript(r.segments);
}

function renderGroups(cats) {
  const groups = {};
  cats.forEach((c) => (groups[c.group] ||= { label: c.group_label, items: [] }).items.push(c));
  const order = ["visual", "hate", "harm", "rhetoric", "institutions", "prosocial", "context"];
  const keys = Object.keys(groups).sort((a, b) => (order.indexOf(a) + 99) % 99 - (order.indexOf(b) + 99) % 99);
  $("#groups").innerHTML = keys.map((g) => {
    const items = groups[g].items.sort((a, b) => b.peak - a.peak);
    const row = (c, hidden) => `<div class="cat${hidden ? " extra" : ""}" data-cat="${c.id}" ${hidden ? "hidden" : ""}>
        <span class="name">${esc(c.label)}${c.flagged_segments ? ` <span class="muted small">· ${c.flagged_segments} ${c.group === "visual" ? "range" : "seg"}</span>` : ""}</span>
        <span class="val">${c.peak.toFixed(2)}</span>
        <span class="track"><span class="fill ${c.severity}" style="width:${Math.max(2, c.peak * 100)}%"></span></span></div>`;
    const visible = items.filter((c, i) => i < 6 || c.peak >= 0.35);
    const rest = items.filter((c) => !visible.includes(c));
    return `<div class="card ${g}"><h3>${esc(groups[g].label)}</h3>${visible.map((c) => row(c, false)).join("")}${rest.map((c) => row(c, true)).join("")}
      ${rest.length ? `<button class="more">Show ${rest.length} more</button>` : ""}</div>`;
  }).join("");
  $("#groups").querySelectorAll(".cat").forEach((el) => el.addEventListener("click", () => openEvidence(el.dataset.cat)));
  $("#groups").querySelectorAll(".more").forEach((b) => b.addEventListener("click", () => {
    b.parentElement.querySelectorAll(".extra").forEach((x) => (x.hidden = false)); b.remove();
  }));
}

function openEvidence(id) {
  const c = report.overall.categories.find((x) => x.id === id); if (!c) return;
  $("#ev-title").textContent = `${c.label} — peak ${c.peak.toFixed(2)} (${c.severity})`;
  const stats = c.group === "visual"
    ? `<p class="muted small">Average ${c.mean.toFixed(2)} · ${c.flagged_segments} time range(s) · ${pct(c.prevalence)} of sampled frames</p>`
    : `<p class="muted small">Average ${c.mean.toFixed(2)} · flagged in ${c.flagged_segments} segment(s) · ${pct(c.prevalence)} of speaking time</p>`;
  const vis = c.group === "visual";
  const spans = vis && (c.intervals || []).length ? `<p class="small">Seen at: ${c.intervals.map((i) => `<a href="#" class="jump" data-t="${i.start}">${esc(i.time)}</a>`).join(", ")}</p>` : "";
  const ev = vis ? (c.evidence.length ? `<p class="muted small">Thumbnails are blurred on purpose. Tap one to jump to that moment in the video.</p><div class="thumbs">` + c.evidence.map((e) =>
      `<button class="thumb" data-t="${e.start}">${e.thumbnail ? `<img src="${e.thumbnail}" alt="Blurred frame at ${esc(e.time)}">` : ""}<span class="mono small">${esc(e.time)} · ${e.score.toFixed(2)}</span></button>`).join("") + `</div>`
      : `<p class="muted">No frame scored above the low threshold.</p>`)
    : c.evidence.length ? c.evidence.map((e) => `<div class="ev" data-t="${e.start}"><span class="mono small muted">${e.time} · ${e.score.toFixed(2)}</span> ${who(e.speaker)} ${attBadge(e)}<div><b>${esc(e.text)}</b></div>${e.original_text ? `<div class="ctx">Original: ${esc(e.original_text)}</div>` : ""}${(e.abuse_terms || []).length ? `<div class="ctx">Abusive terms: ${e.abuse_terms.map(esc).join(", ")}</div>` : ""}${e.context && e.context !== e.text ? `<div class="ctx">In context: ${esc(e.context)}</div>` : ""}</div>`).join("")
    : `<p class="muted">No segment scored above the low threshold.</p>`;
  const below = c.peak < (report.overall.thresholds?.medium ?? 0.55)
    ? `<p class="note">Not flagged: this score is below the flag threshold. The moment below is shown only because it scored highest in this category.</p>` : "";
  $("#ev-body").innerHTML = below + stats + spans + ev;
  $("#ev-body").querySelectorAll(".ev, .thumb, .jump").forEach((el) => el.addEventListener("click", (e) => { e.preventDefault(); seek(+el.dataset.t); }));
  $("#evidence").showModal();
}

function renderCharts(r) {
  const text = css("--text"), muted = css("--muted"), grid = css("--border"), accent = css("--accent");
  Chart.defaults.color = muted; Chart.defaults.font.family = "Inter, system-ui, sans-serif";
  const fused = r.overall.emotions.fused || {};
  const labels = Object.keys(fused);
  charts.push(new Chart($("#c-emotions"), {
    type: "radar",
    data: { labels, datasets: [{ data: labels.map((k) => fused[k]), backgroundColor: accent + "33", borderColor: accent, pointBackgroundColor: accent, borderWidth: 2 }] },
    options: { plugins: { legend: { display: false } }, scales: { r: { beginAtZero: true, grid: { color: grid }, angleLines: { color: grid }, pointLabels: { color: text }, ticks: { display: false } } } },
  }));

  const segs = r.segments;
  charts.push(new Chart($("#c-timeline"), {
    type: "line",
    data: { labels: segs.map((s) => fmt(s.start)), datasets: [{ label: "Sentiment (−1 to +1)", data: segs.map((s) => s.valence), borderColor: accent, backgroundColor: accent + "22", fill: true, tension: 0.3, pointRadius: 2 }] },
    options: { plugins: { legend: { display: false }, tooltip: { callbacks: { afterLabel: (ctx) => segs[ctx.dataIndex].text.slice(0, 90) } } },
      scales: { y: { min: -1, max: 1, grid: { color: grid } }, x: { grid: { display: false }, ticks: { maxTicksLimit: 8 } } },
      onClick: (_, els) => els.length && seek(segs[els[0].index].start) },
  }));

  const det = r.overall.emotions.text_detailed || [];
  charts.push(new Chart($("#c-detailed"), {
    type: "bar",
    data: { labels: det.map((d) => d.label), datasets: [{ data: det.map((d) => d.score), backgroundColor: accent, borderRadius: 4 }] },
    options: { indexAxis: "y", plugins: { legend: { display: false } }, scales: { x: { beginAtZero: true, grid: { color: grid } }, y: { grid: { display: false } } } },
  }));
}

function renderDelivery(o) {
  const d = o.delivery, f = o.face, items = [];
  if (d) {
    items.push(["Speech rate", d.speech_rate_wpm ? `${Math.round(d.speech_rate_wpm)} wpm` : "—"]);
    items.push(["Pitch", d.pitch_mean_hz ? `${Math.round(d.pitch_mean_hz)} Hz` : "—"]);
    items.push(["Pitch variability", d.pitch_variability_hz ? `±${Math.round(d.pitch_variability_hz)} Hz` : "—"]);
    items.push(["Raised voice", pct(d.raised_voice_ratio)]);
    items.push(["Pauses", pct(d.pause_ratio)]);
    const v = d.vocal_emotions && Object.entries(d.vocal_emotions).filter(([k]) => k !== "neutral").sort((a, b) => b[1] - a[1])[0];
    if (v) items.push(["Strongest vocal emotion", `${v[0]} ${pct(v[1])}`]);
  }
  if (f) {
    items.push(["Face visible", pct(f.face_visible_ratio)]);
    const e = f.expressions && Object.entries(f.expressions).filter(([k]) => k !== "neutral").sort((a, b) => b[1] - a[1])[0];
    if (e) items.push(["Strongest facial expression", `${e[0]} ${pct(e[1])}`]);
  }
  if (o.tone_mismatch_mean != null) items.push(["Words vs delivery mismatch", pct(o.tone_mismatch_mean)]);
  const s = o.sentiment?.time_share;
  if (s) items.push(["Negative / positive time", `${pct(s.negative)} / ${pct(s.positive)}`]);
  $("#delivery").innerHTML = items.length ? items.map(([k, v]) => `<div class="stat"><div class="k">${k}</div><div class="v">${esc(v)}</div></div>`).join("")
    : `<p class="muted">Voice and face analysis were not available for this input.</p>`;
}

function renderTranscript(segs) {
  const multi = (report.overall.speakers || []).length > 1;
  const th = { low: 0.35, medium: 0.55, high: 0.75 };
  const lvl = (v) => (v >= th.high ? "high" : v >= th.medium ? "medium" : "low");
  const cats = report.overall.categories;
  const labels = Object.fromEntries(cats.filter((c) => !["prosocial", "context"].includes(c.group)).map((c) => [c.id, c.label]));
  const info = new Set(cats.filter((c) => c.group === "institutions").map((c) => c.id));
  $("#transcript").innerHTML = segs.map((s) => {
    const tags = Object.entries(s.categories).filter(([k, v]) => labels[k] && v >= th.low).sort((a, b) => b[1] - a[1]).slice(0, 5)
      .map(([k, v]) => `<span class="tag ${info.has(k) ? "info" : lvl(v)}">${esc(labels[k])} ${v.toFixed(2)}</span>`).join("");
    const cls = s.valence <= -0.4 ? "neg" : s.valence >= 0.4 ? "pos" : "";
    const chosen = s.attribution_source === "reviewer" ? s.attribution : "auto";
    const att = s.attribution ? `<div class="att-row">${attBadge(s)}
        <select class="att" data-id="${s.id}" aria-label="Whose view is this?">
          <option value="auto" ${chosen === "auto" ? "selected" : ""}>Attribution: automatic</option>
          <option value="own" ${chosen === "own" ? "selected" : ""}>Speaker's own view</option>
          <option value="quoted" ${chosen === "quoted" ? "selected" : ""}>Quoting / describing others</option>
        </select></div>` : "";
    return `<div class="seg ${cls}" data-t="${s.start}" data-spk="${esc(s.speaker || "")}"><span class="t">${fmt(s.start)}</span><div>${multi ? who(s.speaker) : ""}<div>${esc(s.text)}</div>
      ${s.original_text ? `<div class="orig">${esc(s.original_text)}</div>` : ""}${tags ? `<div class="tags">${tags}</div>` : ""}${att}</div></div>`;
  }).join("");
  $("#transcript").querySelectorAll(".seg").forEach((el) => {
    el.addEventListener("click", (e) => { if (!e.target.closest(".att")) seek(+el.dataset.t); });
    el.hidden = !!spkFilter && el.dataset.spk !== spkFilter;
  });
  $("#transcript").querySelectorAll("select.att").forEach((sel) => sel.addEventListener("change", () => setAttribution(sel)));
  const player = $("#player");
  player.ontimeupdate = () => {
    const t = player.currentTime;
    $("#transcript").querySelectorAll(".seg").forEach((el, i) => el.classList.toggle("active", t >= segs[i].start && t < segs[i].end));
  };
}

/* ------------------------------------------------------------- speakers */
function renderSpeakers(speakers) {
  const multi = speakers.length > 1;
  $("#speakers-wrap").hidden = !multi;
  $("#spk-filter").innerHTML = multi ? [`<span class="chip ${spkFilter ? "" : "on"}" data-f="">All</span>`]
    .concat(speakers.map((sp) => `<span class="chip ${spkFilter === sp.id ? "on" : ""}" data-f="${esc(sp.id)}" style="--spk:${spkColor(sp.id)}"><span class="dot"></span> ${esc(spkName(sp.id))}</span>`)).join("") : "";
  $("#spk-filter").querySelectorAll(".chip").forEach((c) => c.addEventListener("click", () => {
    spkFilter = c.dataset.f || null; renderSpeakers(speakers); renderTranscript(report.segments);
  }));
  if (!multi) return;
  $("#speakers").innerHTML = speakers.map((sp) => {
    const sh = sp.sentiment?.time_share || {};
    const cats = (sp.top_categories || []).filter((c) => c.peak >= 0.2).slice(0, 4);
    const delivery = sp.delivery?.speech_rate_wpm ? ` · ${Math.round(sp.delivery.speech_rate_wpm)} wpm` : "";
    return `<div class="card spk-card" style="--spk:${spkColor(sp.id)}">
      <div class="spk-top">
        <div><button class="spk-name" data-id="${esc(sp.id)}"><span class="dot"></span>${esc(spkName(sp.id))}</button>
          <div class="muted small">${fmt(sp.speaking_time)} · ${pct(sp.share)} of speech · ${sp.segments} segments${delivery}</div></div>
        <div class="spk-risk"><b>${sp.risk_score}</b><span class="pill ${sp.risk_level}">${sp.risk_level}</span></div>
      </div>
      <div class="share"><span style="width:${pct(sp.share)}"></span></div>
      <p class="small">Mostly <b>${esc(sp.sentiment?.dominant || "neutral")}</b> · ${pct(sh.negative)} negative / ${pct(sh.positive)} positive${sp.top_emotion ? ` · strongest emotion <b>${esc(sp.top_emotion.label)}</b>` : ""}</p>
      ${cats.length ? `<div class="mini">${cats.map((c) => `<span>${esc(c.label)}</span><span class="v">${c.peak.toFixed(2)}</span><span class="track" style="grid-column:1/-1;height:5px;background:var(--surface-2);border-radius:99px;overflow:hidden"><span class="fill ${c.severity}" style="display:block;height:100%;width:${Math.max(2, c.peak * 100)}%"></span></span>`).join("")}</div>` : `<p class="muted small">No concerning categories.</p>`}
      ${(sp.criticises || []).length ? `<p class="small">Criticises: ${sp.criticises.map((c) => esc(c.label.replace(/^Criticises (the )?/, ""))).join(", ")} <span class="muted">(informational)</span></p>` : ""}
      ${(sp.prosocial || []).length ? `<p class="small muted">Positive: ${sp.prosocial.map((c) => esc(c.label.toLowerCase())).join(", ")}</p>` : ""}
    </div>`;
  }).join("");
  $("#speakers").querySelectorAll(".spk-name").forEach((b) => b.addEventListener("click", () => {
    const v = prompt("Name this speaker", spkName(b.dataset.id));
    if (v && v.trim()) { names[b.dataset.id] = v.trim().slice(0, 40); renderSpeakers(speakers); renderTranscript(report.segments); }
  }));
}

/* -------------------------------------------------------------- credits */
fetch("/api/credits").then((r) => r.json()).then((c) => {
  $("#credits").innerHTML = (c.models || []).map((m) =>
    `<li><a href="${esc(m.url || "#")}" target="_blank" rel="noopener">${esc(m.model)}</a> — ${esc(m.license)}${m.attribution ? `. ${esc(m.attribution)}` : ""}</li>`).join("")
    + `<li>Licence profile: ${esc(c.license_profile)}</li>`;
}).catch(() => {});

/* ---------------------------------------------------------- attribution */
function attBadge(x) {
  const by = x.attribution_source === "reviewer" ? " · set by you" : "";
  if (x.attribution === "quoted") return `<span class="att-badge quoted">Quoting others${by}</span>`;
  if (x.attribution === "possibly_quoted") return `<span class="att-badge maybe">Possibly quoting${by}</span>`;
  if (x.attribution === "own" && by) return `<span class="att-badge own">Own view${by}</span>`;
  return "";
}

async function setAttribution(sel) {
  sel.disabled = true;
  try {
    const r = await fetch("/api/rescore", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ report, overrides: { [sel.dataset.id]: sel.value } }) });
    const j = await r.json();
    if (!r.ok) throw new Error(j.detail || r.statusText);
    const y = window.scrollY;
    render(j, true);
    window.scrollTo({ top: y });
  } catch (e) {
    alert("Could not update: " + e.message);
    sel.disabled = false;
  }
}
