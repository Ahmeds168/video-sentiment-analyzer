/* Spectra report view: renders an analysis report. Shared by the dashboard and the customer viewer. */
const READ_ONLY = document.body.dataset.readonly === "1";
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (t) => { t = Math.max(0, Math.round(t)); const m = Math.floor(t / 60), s = t % 60; return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`; };
const pct = (x) => `${Math.round((x || 0) * 100)}%`;

let file = null, report = null, mediaUrl = null, charts = [], currentJob = null, fromFile = false;
let names = {}, spkFilter = null, trQuery = "", trHit = -1;
const SPK_COLORS = ["#4f46e5", "#0f9d8a", "#e36b2c", "#c2417d", "#2b8fd6", "#8a6d1f", "#6b4fd8", "#3f8a3a"];
const spkColor = (id) => { const i = (report?.overall?.speakers || []).findIndex((s) => s.id === id); return SPK_COLORS[(i < 0 ? 0 : i) % SPK_COLORS.length]; };
const spkName = (id) => names[id] || id;
const ROLE_NAMES = { journalist: "journalist / political analyst", anchor: "news anchor / host", politician: "politician",
  official: "government or security official", religious: "religious speaker", activist: "activist / campaigner",
  interviewee: "interviewee / member of the public", comedian: "comedian / satirist", other: "other" };
const GENRE_LABELS = { commentary: "Political commentary / news analysis", speech: "Speech / rally", interview: "Interview",
  debate: "Debate", sermon: "Sermon / religious talk", satire: "Satire / comedy", vlog: "Vlog / personal video" };
const spkRole = (id) => ROLE_NAMES[report?.meta?.speaker_profiles?.[id]?.role] || "";
const who = (id) => id ? `<span class="who" style="--spk:${spkColor(id)}"><span class="dot"></span>${esc(spkName(id))}</span>` : "";

/* --------------------------------------------------------------- render */
function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
function seek(t) { const p = $("#player"); if (!mediaUrl) return; p.currentTime = t; p.play().catch(() => {}); $("#evidence").open && $("#evidence").close(); dock.wake(); }

// Whisper reports ISO codes ("hi"); show names ("Hindi"). The browser knows every language's name.
const langName = (code) => { try { return new Intl.DisplayNames(["en"], { type: "language" }).of(code) || code; } catch { return code; } };
const withLangNames = (text) => String(text || "").replace(/\(language: ([a-z]{2,3})\b/g, (_, c) => `(language: ${langName(c)}`);

// Size the player for video unless the file has no picture. Older reports have no has_video, so fall
// back to whether any visual check ran (face analysis alone can be skipped when OpenCV is broken).
const isAudioOnly = (m) => m?.has_video != null ? !m.has_video
  : m?.modalities ? !(m.modalities.face || m.modalities.visual_content)
  : false;                         // no information (e.g. transcript-only links made before has_video): show it as video

// A "Transcript" order: show the searchable transcript and hide every score, chart and flag.
const isTranscript = (r) => r?.meta?.report_kind === "transcript";
const isAnalysis = (r) => r?.meta?.report_kind === "analysis";       // scores only: no full transcript
function hideSection(el, hide) {         // the element plus the heading and notes just above it
  if (!el) return;
  el.hidden = hide;
  for (let p = el.previousElementSibling; p && !p.matches(".grid, #speakers-wrap, .tr-head"); p = p.previousElementSibling) {
    p.hidden = hide; if (p.tagName === "H2") break;
  }
}

function mediaNote(text, retry) {
  const n = $("#media-note"); if (!n) return;
  n.hidden = !text; n.textContent = text || "";
  if (text && retry) {
    const b = document.createElement("button"); b.type = "button"; b.className = "btn ghost small-btn"; b.textContent = "Try again";
    b.addEventListener("click", retry); n.append(" ", b);
  }
}
function watchPlayer(player) {
  if (player.dataset.watched) return; player.dataset.watched = "1";
  player.addEventListener("error", () => {
    if (!player.getAttribute("src")) return;
    mediaNote("The video couldn't be loaded (this is usually a connection problem).", () => {
      mediaNote(""); const t = player.currentTime || 0; player.src = mediaUrl; player.load();
      player.addEventListener("loadedmetadata", () => { try { player.currentTime = t; } catch {} }, { once: true });
    });
  });
  player.addEventListener("loadeddata", () => mediaNote(""));
}

function render(r, keep = false) {
  report = r; show("#results");
  const TX = isTranscript(r);
  document.body.classList.toggle("tx-only", TX);
  if ($(".risk-card")) $(".risk-card").hidden = TX;
  hideSection($("#groups"), TX); hideSection(document.querySelector(".grid.charts"), TX);
  const AN = isAnalysis(r);
  [".tr-head", ".tr-search", "#transcript"].forEach((s) => { if ($(s)) $(s).hidden = AN; });
  if (!keep) window.scrollTo({ top: 0 });
  const o = r.overall, m = r.meta;
  const player = $("#player");
  mediaNote("");
  if (mediaUrl) {
    watchPlayer(player);
    if (!keep) { player.src = mediaUrl; player.hidden = false; }
    player.classList.toggle("audio-only", isAudioOnly(m));
    if ($("#attach")) $("#attach").hidden = true;
  } else if (fromFile && r.segments?.length && $("#attach")) {
    // report opened from a JSON file: keep the card so the original video can be attached
    player.hidden = true; player.removeAttribute("src"); $("#attach").hidden = false;
    player.closest(".media-card").hidden = false;
  } else if (READ_ONLY) {
    // a customer link made without the video: say so, instead of leaving them looking for a player
    player.hidden = true; player.removeAttribute("src");
    player.closest(".media-card").hidden = false;
    mediaNote("This link was shared without the video. Ask the person who sent it if you need the recording.");
  } else player.closest(".media-card").hidden = true;

  const metaBits = [m.filename && `<span>${esc(m.filename)}</span>`, m.duration && `<span>${fmt(m.duration)}</span>`,
    m.language && `<span>Language: ${esc(langName(m.language))}${m.language_source === "chosen" ? " (chosen)" : ""}${m.translated ? " → English" : ""}</span>`,
    !READ_ONLY && m.whisper_model && `<span>Whisper: ${esc(m.whisper_model)}</span>`,
    !READ_ONLY && m.mode && `<span>Mode: ${esc(m.mode)}</span>`,
    (o.speakers || []).length && `<span>Speakers: ${o.speakers.length}</span>`,
    GENRE_LABELS[m.genre] && `<span>Type: ${esc(GENRE_LABELS[m.genre])}</span>`,
    m.second_check && `<span>Second check: ${m.second_check.reviewed || 0} passage(s)${m.second_check.with_context ? " with your context" : ""}</span>`,
    !READ_ONLY && m.processing_seconds && `<span>Processed in ${m.processing_seconds}s</span>`,
    m.modalities && `<span>Checked: ${Object.entries(m.modalities).filter(([, v]) => v).map(([k]) => k.replace("_", " ")).join(", ")}</span>`];
  $("#meta").innerHTML = metaBits.filter(Boolean).join("");

  $("#risk-num").textContent = o.risk_score;
  $("#risk-level").textContent = o.risk_level; $("#risk-level").className = `pill ${o.risk_level}`;
  $("#summary").textContent = withLangNames(o.summary);     // older reports stored the code
  $("#flags").innerHTML = (o.flags || []).map((f) => `<span class="chip" data-cat="${f.id}"><b>${esc(f.label)}</b> · ${f.peak.toFixed(2)}</span>`).join("");
  $("#flags").querySelectorAll(".chip").forEach((c) => c.addEventListener("click", () => openEvidence(c.dataset.cat)));

  if (!keep) { spkFilter = null; trQuery = ""; if ($("#tr-q")) $("#tr-q").value = ""; }
  names = Object.fromEntries(Object.entries(m.speaker_profiles || {}).filter(([, p]) => p.name).map(([k, p]) => [k, p.name]));
  renderSpeakers(o.speakers || []);
  renderContext(r);
  renderGroups(o.categories || []);
  charts.forEach((c) => c.destroy()); charts = [];
  if (!TX && window.Chart && r.segments.length) renderCharts(r);
  if (!TX) renderDelivery(o);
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
        <span class="name">${esc(c.label)}${c.dismissed ? ` <span class="muted small">· ${READ_ONLY ? "checked: not present" : "dismissed by you"}</span>` : ""}${c.flagged_segments ? ` <span class="muted small">· ${c.flagged_segments} ${c.group === "visual" ? "range" : "seg"}</span>` : ""}</span>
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
    : c.evidence.length ? c.evidence.map((e) => `<div class="ev" data-t="${e.start}"><span class="mono small muted">${e.time} · ${e.score.toFixed(2)}</span> ${who(e.speaker)} ${attBadge(e)}<div><b>${esc(e.text)}</b></div>${e.original_text ? `<div class="ctx">Original: ${esc(e.original_text)}</div>` : ""}${(e.abuse_terms || []).length ? `<div class="ctx">Abusive terms: ${e.abuse_terms.map(esc).join(", ")}</div>` : ""}${e.context && e.context !== e.text ? `<div class="ctx">In context: ${esc(e.context)}</div>` : ""}${reviewLine(e)}${labelButtons(e.segment_id, c.id, e.label)}</div>`).join("")
    : `<p class="muted">No segment scored above the low threshold.</p>`;
  const cleared = vis ? "" : clearedList(c);
  const below = c.peak < (report.overall.thresholds?.medium ?? 0.55)
    ? `<p class="note">Not flagged: this score is below the flag threshold. The moment below is shown only because it scored highest in this category.</p>` : "";
  const review = !vis ? "" : c.dismissed
    ? `<p class="note">${READ_ONLY ? "A reviewer checked the video and this content is not present." : "You marked this as not in the video."}</p>${READ_ONLY ? "" : `<button class="btn ghost vis-fix" data-v="auto">Restore this flag</button>`}`
    : (!READ_ONLY && c.peak > 0 ? `<p class="small muted">Checked the moments above and it isn't there?</p><button class="btn ghost vis-fix" data-v="dismissed">Not in the video: dismiss this flag</button>` : "");
  $("#ev-body").innerHTML = (c.dismissed ? "" : below + stats + spans + ev + cleared) + review;
  $("#ev-body").querySelectorAll("button.lbl").forEach((b) => b.addEventListener("click", (e) => {
    e.stopPropagation(); setLabel(b.dataset.seg, c.id, b.dataset.v, b);
  }));
  $("#ev-body").querySelector(".vis-fix")?.addEventListener("click", (e) => setVisual(c.id, e.target.dataset.v, e.target));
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
    options: { plugins: { legend: { display: false }, tooltip: { callbacks: { afterLabel: (ctx) => (segs[ctx.dataIndex].text || "").slice(0, 90) } } },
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
    const att = !s.attribution ? "" : READ_ONLY ? (attBadge(s) ? `<div class="att-row">${attBadge(s)}</div>` : "") : `<div class="att-row">${attBadge(s)}
        <select class="att" data-id="${s.id}" aria-label="Whose view is this?">
          <option value="auto" ${chosen === "auto" ? "selected" : ""}>Attribution: automatic</option>
          <option value="own" ${chosen === "own" ? "selected" : ""}>Speaker's own view</option>
          <option value="quoted" ${chosen === "quoted" ? "selected" : ""}>Quoting / describing others</option>
        </select></div>`;
    return `<div class="seg ${cls}" data-t="${s.start}" data-spk="${esc(s.speaker || "")}"><span class="t">${fmt(s.start)}</span><div>${multi ? who(s.speaker) : ""}<div class="tx">${esc(s.text)}</div>
      ${s.original_text ? `<div class="orig">${esc(s.original_text)}</div>` : ""}${tags ? `<div class="tags">${tags}</div>` : ""}${att}</div></div>`;
  }).join("");
  $("#transcript").querySelectorAll(".seg").forEach((el) => {
    el.addEventListener("click", (e) => { if (!e.target.closest(".att")) seek(+el.dataset.t); });
  });
  applyTranscriptFilter();
  $("#transcript").querySelectorAll("select.att").forEach((sel) => sel.addEventListener("change", () => setAttribution(sel)));
  const player = $("#player");
  player.ontimeupdate = () => {
    const t = player.currentTime;
    $("#transcript").querySelectorAll(".seg").forEach((el, i) => el.classList.toggle("active", t >= segs[i].start && t < segs[i].end));
  };
}

/* ------------------------------------------------------- transcript search */
// Searches the English text, the original Urdu/Punjabi and the speaker's name; shows only matching
// lines, highlights the matches, and steps through them with Enter / the arrow buttons.
const norm = (t) => String(t || "").toLowerCase().normalize("NFKC");
function mark(text, q) {
  const raw = String(text || "");
  if (!q) return esc(raw);
  const low = norm(raw);
  if (low.length !== raw.length) return esc(raw);          // normalisation changed offsets: don't risk a wrong highlight
  let out = "", i = 0, j;
  while ((j = low.indexOf(q, i)) !== -1) { out += esc(raw.slice(i, j)) + `<mark>${esc(raw.slice(j, j + q.length))}</mark>`; i = j + q.length; }
  return out + esc(raw.slice(i));
}
// Names are spelled many ways in English (Sahil, Saahil, Sahel). When nothing matches exactly, compare
// Latin words by their consonants so close spellings still turn up.
const skel = (w) => norm(w).replace(/[^a-z]/g, "").replace(/(?!^)[aeiouy]/g, "").replace(/(.)\1+/g, "$1");
const fuzzyOk = (q) => /^[a-z]{3,}$/.test(q) && skel(q).length >= 2;
const fuzzyHit = (text, q) => String(text || "").split(/\s+/).some((w) => skel(w) === skel(q));
function markFuzzy(text, q) {
  return String(text || "").split(/(\s+)/).map((w) => (/\S/.test(w) && skel(w) === skel(q) ? `<mark>${esc(w)}</mark>` : esc(w))).join("");
}
function applyTranscriptFilter() {
  if (!report) return;
  const q = norm(trQuery.trim()), segs = report.segments || [];
  const els = [...document.querySelectorAll("#transcript .seg")];
  let hits = 0;
  const exact = (s) => [s.text, s.original_text, spkName(s.speaker)].some((t) => norm(t).includes(q));
  const fuzzy = q && fuzzyOk(q) && !segs.some((s, i) => exact(s) && (!spkFilter || els[i]?.dataset.spk === spkFilter));
  els.forEach((el, i) => {
    const s = segs[i] || {};
    const spkOk = !spkFilter || el.dataset.spk === spkFilter;
    const match = !q || (fuzzy ? [s.text, spkName(s.speaker)].some((t) => fuzzyHit(t, q)) : exact(s));
    el.hidden = !(spkOk && match);
    el.classList.remove("hit");
    const tx = el.querySelector(".tx"), orig = el.querySelector(".orig");
    if (tx) tx.innerHTML = fuzzy ? markFuzzy(s.text, q) : mark(s.text, q);
    if (orig) orig.innerHTML = fuzzy ? esc(s.original_text || "") : mark(s.original_text, q);
    if (q && spkOk && match) hits++;
  });
  trHit = -1;
  const count = $("#tr-count");
  if (count) count.textContent = q ? (hits ? `${hits} line${hits === 1 ? "" : "s"} match${fuzzy ? " (similar spelling)" : ""}` : "No matches") : "";
  ["#tr-prev", "#tr-next"].forEach((b) => { if ($(b)) $(b).hidden = !q || hits < 2; });
}
function stepMatch(dir) {
  const els = [...document.querySelectorAll("#transcript .seg:not([hidden])")];
  if (!els.length || !trQuery.trim()) return;
  trHit = (trHit + dir + els.length) % els.length;
  els.forEach((el, i) => el.classList.toggle("hit", i === trHit));
  els[trHit].scrollIntoView({ block: "nearest", behavior: "smooth" });
  $("#tr-count").textContent = `${trHit + 1} of ${els.length} lines`;
}
if ($("#tr-q")) {
  let timer;
  $("#tr-q").addEventListener("input", (e) => { clearTimeout(timer); timer = setTimeout(() => { trQuery = e.target.value; applyTranscriptFilter(); }, 150); });
  $("#tr-q").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); trQuery = e.target.value; if (trHit === -1 && !document.querySelector("#transcript .hit")) applyTranscriptFilter(); stepMatch(e.shiftKey ? -1 : 1); } });
  $("#tr-next").addEventListener("click", () => stepMatch(1));
  $("#tr-prev").addEventListener("click", () => stepMatch(-1));
}

/* ------------------------------------------------------------- speakers */
function renderSpeakers(speakers) {
  const multi = speakers.length > 1;
  const TX = isTranscript(report);
  $("#speakers-wrap").hidden = !multi || TX;
  $("#spk-filter").innerHTML = multi ? [`<span class="chip ${spkFilter ? "" : "on"}" data-f="">All</span>`]
    .concat(speakers.map((sp) => `<span class="chip ${spkFilter === sp.id ? "on" : ""}" data-f="${esc(sp.id)}" style="--spk:${spkColor(sp.id)}"><span class="dot"></span> ${esc(spkName(sp.id))}</span>`)).join("") : "";
  $("#spk-filter").querySelectorAll(".chip").forEach((c) => c.addEventListener("click", () => {
    spkFilter = c.dataset.f || null; renderSpeakers(speakers); renderTranscript(report.segments);
  }));
  if (!multi || TX) return;
  $("#speakers").innerHTML = speakers.map((sp) => {
    const sh = sp.sentiment?.time_share || {};
    const cats = (sp.top_categories || []).filter((c) => c.peak >= 0.2).slice(0, 4);
    const delivery = sp.delivery?.speech_rate_wpm ? ` · ${Math.round(sp.delivery.speech_rate_wpm)} wpm` : "";
    return `<div class="card spk-card" style="--spk:${spkColor(sp.id)}">
      <div class="spk-top">
        <div>${READ_ONLY ? `<span class="spk-name"><span class="dot"></span>${esc(spkName(sp.id))}</span>` : `<button class="spk-name" data-id="${esc(sp.id)}"><span class="dot"></span>${esc(spkName(sp.id))}</button>`}
          ${spkRole(sp.id) ? `<div class="small">${esc(spkRole(sp.id))}</div>` : ""}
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
  $("#speakers").querySelectorAll("button.spk-name").forEach((b) => b.addEventListener("click", () => {
    const v = prompt("Name this speaker", spkName(b.dataset.id));
    if (v && v.trim()) saveContext({ [`speaker:${b.dataset.id}:name`]: v.trim().slice(0, 60) }).catch((e) => alert("Could not save: " + e.message));
  }));
}

/* ------------------------------------------------ video and speakers */
function speakerIds(r) {
  const ids = (r.overall.speakers || []).map((s) => s.id);
  if (ids.length) return ids;
  return [...new Set((r.segments || []).map((s) => s.speaker).filter(Boolean))];
}

function renderContext(r) {
  const box = $("#context");
  if (!box) return;                                    // the customer view has no editing panel
  box.hidden = READ_ONLY || !(r.segments || []).length || !(r.segments[0] && "zero_shot" in r.segments[0]);
  if (box.hidden) return;
  const prof = r.meta.speaker_profiles || {};
  $("#ctx-genre").value = r.meta.genre || "auto";
  const ids = speakerIds(r);
  $("#ctx-speakers").innerHTML = ids.length ? ids.map((id) => `<div class="ctx-row" data-id="${esc(id)}">
      ${who(id)}
      <input class="field ctx-name" type="text" maxlength="60" placeholder="Name (optional)" value="${esc(prof[id]?.name || "")}">
      <select class="ctx-role"><option value="">Role: not set</option>${Object.entries(ROLE_NAMES).map(([k, v]) =>
        `<option value="${k}" ${prof[id]?.role === k ? "selected" : ""}>${esc(v)}</option>`).join("")}</select>
    </div>`).join("") : `<p class="muted small">No separate speakers were detected.</p>`;
  $("#ctx-save").onclick = () => withStatus(() => saveContext(contextOverrides()), "Saved");
  $("#ctx-recheck").onclick = () => withStatus(async () => { await saveContext(contextOverrides()); await recheck(); }, "Second check updated");
}

function contextOverrides() {
  const o = { genre: $("#ctx-genre").value };
  $("#ctx-speakers").querySelectorAll(".ctx-row").forEach((row) => {
    o[`speaker:${row.dataset.id}:name`] = row.querySelector(".ctx-name").value.trim();
    o[`speaker:${row.dataset.id}:role`] = row.querySelector(".ctx-role").value;
  });
  return o;
}

async function withStatus(fn, done) {
  const btns = [$("#ctx-save"), $("#ctx-recheck")];
  btns.forEach((b) => (b.disabled = true));
  try { await fn(); $("#ctx-status").textContent = done; }
  catch (e) { $("#ctx-status").textContent = "Could not update: " + e.message; }
  finally { btns.forEach((b) => (b.disabled = false)); }
}

async function saveContext(overrides) {
  const r = await fetch("/api/rescore", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ report, overrides }) });
  const j = await r.json();
  if (!r.ok) throw new Error(j.detail || r.statusText);
  const y = window.scrollY; render(j, true); window.scrollTo({ top: y });
}

async function recheck() {
  const r = await fetch("/api/reverify", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ report }) });
  const j = await r.json();
  if (!r.ok) throw new Error(j.detail || r.statusText);
  for (;;) {
    await new Promise((res) => setTimeout(res, 2000));
    const s = await (await fetch(`/api/jobs/${j.job_id}`)).json();
    if (s.status === "error") throw new Error(s.error || "the second check failed");
    if (s.status === "done") { const y = window.scrollY; render(s.result, true); window.scrollTo({ top: y }); return; }
    $("#ctx-status").textContent = `${s.stage || "Second check"} · ${Math.round((s.progress || 0) * 100)}%`;
  }
}

/* ----------------------------------------- second check and flag labels */
function reviewLine(e) {
  if (!e.review) return "";
  return `<div class="review ${e.review.keep ? "ok" : "no"}"><b>Second check: ${e.review.keep ? "confirmed" : "not confirmed"}</b>${e.review.reason ? ` · ${esc(e.review.reason)}` : ""}</div>`;
}

function labelButtons(segId, cid, current) {
  if (READ_ONLY) return current === "correct" ? `<div class="review ok"><b>Checked by a reviewer</b></div>` : "";
  const b = (v, text) => `<button class="lbl ${current === v ? "on" : ""}" data-seg="${segId}" data-v="${current === v ? "auto" : v}" title="${current === v ? "Undo" : ""}">${text}</button>`;
  return `<div class="lbl-row"><span class="muted small">Is this flag right?</span>${b("correct", "✓ Correct")}${b("false", "✗ False flag")}</div>`;
}

function clearedList(c) {
  const cl = c.review_cleared || [], fl = c.false_labelled || [];
  if (!cl.length && !fl.length) return "";
  let out = "";
  if (cl.length) {
    out += `<details class="cleared"><summary>${cl.length} moment${cl.length > 1 ? "s" : ""} cleared by the second check</summary>` +
      cl.map((x) => `<div class="ev" data-t="${x.start ?? 0}"><span class="mono small muted">${esc(x.time)}</span><div>${esc(x.text)}</div>` +
        `${x.reason ? `<div class="ctx">Why: ${esc(x.reason)}</div>` : ""}` +
        `${READ_ONLY ? "" : `<div class="lbl-row"><button class="lbl" data-seg="${x.segment_id}" data-v="correct">It is a real flag</button><button class="lbl" data-seg="${x.segment_id}" data-v="false">Agree, false flag</button></div>`}</div>`).join("") +
      `</details>`;
  }
  if (fl.length) {
    out += `<details class="cleared"><summary>${fl.length} moment${fl.length > 1 ? "s" : ""} ${READ_ONLY ? "checked by a reviewer and removed" : "you marked as false flags"}</summary>` +
      fl.map((x) => `<div class="ev"><span class="mono small muted">${esc(x.time)}</span><div>${esc(x.text)}</div>` +
        `${READ_ONLY ? "" : `<div class="lbl-row"><button class="lbl" data-seg="${x.segment_id}" data-v="auto">Undo</button></div>`}</div>`).join("") +
      `</details>`;
  }
  return out;
}

async function setLabel(segId, cid, value, btn) {
  btn.disabled = true;
  try {
    const r = await fetch("/api/rescore", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ report, overrides: { [`label:${segId}:${cid}`]: value } }) });
    const j = await r.json();
    if (!r.ok) throw new Error(j.detail || r.statusText);
    $("#evidence").close();
    const y = window.scrollY; render(j, true); window.scrollTo({ top: y });
    openEvidence(cid);
  } catch (e) {
    alert("Could not update: " + e.message);
    btn.disabled = false;
  }
}

/* ---------------------------------------------------------- attribution */
function attBadge(x) {
  const by = x.attribution_source === "reviewer" ? (READ_ONLY ? " · reviewed" : " · set by you") : "";
  if (x.attribution === "quoted") return `<span class="att-badge quoted">Quoting others${by}</span>`;
  if (x.attribution === "possibly_quoted") return `<span class="att-badge maybe">Possibly quoting${by}</span>`;
  if (x.attribution === "own" && by) return `<span class="att-badge own">Own view${by}</span>`;
  return "";
}

async function setVisual(cid, value, btn) {
  btn.disabled = true;
  try {
    const r = await fetch("/api/rescore", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ report, overrides: { [`visual:${cid}`]: value } }) });
    const j = await r.json();
    if (!r.ok) throw new Error(j.detail || r.statusText);
    $("#evidence").close();
    const y = window.scrollY; render(j, true); window.scrollTo({ top: y });
  } catch (e) {
    alert("Could not update: " + e.message);
    btn.disabled = false;
  }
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

/* ------------------------------------------------------- floating player */
// When the player scrolls out of view it floats (see .player-dock.docked in style.css), so a time
// tapped in the transcript or a flag list plays where the reader can see it. Its place in the card
// keeps its height, so the page doesn't jump. × closes it; tapping another time brings it back.
const dock = (() => {
  const slot = document.querySelector(".player-slot"), box = document.querySelector(".player-dock");
  const player = $("#player"), closeBtn = document.querySelector(".dock-close"), showBtn = document.querySelector(".dock-show");
  if (!slot || !box || !player || !("IntersectionObserver" in window)) return { wake() {} };
  let past = false, closed = false;
  const loaded = () => !$("#results").hidden && !player.hidden && !!player.currentSrc;
  function refresh() {
    const on = past && !closed && loaded();
    if (on && !box.classList.contains("docked")) slot.style.height = `${slot.offsetHeight}px`;
    if (!on) slot.style.height = "";
    box.classList.toggle("docked", on);
    if (closeBtn) closeBtn.hidden = !on;
    if (showBtn) showBtn.hidden = !(past && closed && loaded());
    document.body.style.paddingBottom = on ? `${box.offsetHeight + 24}px` : "";   // the page's end stays reachable
  }
  new IntersectionObserver(([e]) => { past = !e.isIntersecting && e.boundingClientRect.bottom <= 64; refresh(); },
    { rootMargin: "-64px 0px 0px 0px" }).observe(slot);   // 64px: the menu stuck at the top
  closeBtn?.addEventListener("click", () => { closed = true; refresh(); showBtn?.focus(); });
  showBtn?.addEventListener("click", () => { closed = false; refresh(); closeBtn?.focus(); });
  ["loadedmetadata", "emptied"].forEach((ev) => player.addEventListener(ev, refresh));
  window.addEventListener("resize", refresh);   // phone turned sideways: keep the page-end space right
  return { wake() { closed = false; refresh(); } };
})();
