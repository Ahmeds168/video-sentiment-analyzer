/* Spectra dashboard: upload, poll, history, sharing. Rendering lives in report.js. */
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
  if (id !== "#progress") resetStop();
  $("#history").hidden = id !== "#upload" || !$("#history-list").children.length;
  $("#inbox").hidden = id !== "#upload" || !intakeOn;
  $("#all-shares").hidden = id !== "#upload" || !sharesOn;
}
// ---- Stop button: cancels an upload, or stops a queued/running analysis on the server
let uploadXhr = null, stopAt = 0, forced = false;
function resetStop() {
  stopAt = 0; forced = false;
  const b = $("#stop-job"); b.hidden = false; b.disabled = false; b.textContent = "Stop analysis";
}
$("#stop-job").addEventListener("click", async () => {
  if (uploadXhr) { uploadXhr.abort(); uploadXhr = null; return goHome(); }   // nothing has started yet
  if (!currentJob || stopAt) return;
  if (!confirm("Stop this analysis? The work done so far is thrown away and nothing is saved.")) return;
  const b = $("#stop-job"); b.disabled = true; b.textContent = "Stopping…";
  stopAt = Date.now();
  try {
    const r = await fetch(`/api/jobs/${currentJob}/stop`, { method: "POST" });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    $("#stage").textContent = "Stopping…";
  } catch (e) { stopAt = 0; b.disabled = false; b.textContent = "Stop analysis"; alert("Couldn't stop it: " + e.message); }
});
function setProgress(f, stage) { $("#bar-fill").style.width = pct(f); $("#pct").textContent = pct(f); $("#stage").textContent = stage; }
function fail(msg, title = "Analysis failed.") {
  show("#error");
  $("#error").innerHTML = `<strong>${esc(title)}</strong> ${esc(msg)} <p><button class="btn" id="err-back">Back</button></p>`;
  $("#err-back").addEventListener("click", goHome);
}

const linkUrl = () => $("#link-url").value.trim();
const linkReady = () => { $("#go").disabled = !file && !linkUrl(); };
["input", "change", "paste", "keyup", "blur"].forEach((ev) => $("#link-url").addEventListener(ev, () => setTimeout(linkReady, 0)));
$("#link-box").addEventListener("toggle", linkReady);
async function analyzeLink() {
  show("#progress"); setProgress(0, "Sending the link…");
  try {
    const r = await fetch("/api/analyze-url", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: linkUrl(), mode: mode(), num_speakers: +$("#spk").value, language: $("#lang").value,
        genre: $("#genre").value, start: $("#link-start").value.trim() || null, end: $("#link-end").value.trim() || null,
        audio_only: $("#link-audio").checked }) });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) return fail(j.detail || r.statusText, "Couldn't use that link.");
    mediaUrl = null; poll(j.job_id);
  } catch (e) { fail(e.message); }
}

$("#go").addEventListener("click", () => {
  if (!file && linkUrl()) return analyzeLink();
  if (!file) return;
  show("#progress"); setProgress(0, "Uploading…");
  const fd = new FormData(); fd.append("file", file); fd.append("mode", mode()); fd.append("num_speakers", $("#spk").value); fd.append("language", $("#lang").value); fd.append("genre", $("#genre").value);
  const xhr = new XMLHttpRequest(); uploadXhr = xhr;
  xhr.open("POST", "/api/analyze");
  xhr.upload.onprogress = (e) => e.lengthComputable && setProgress(0.05 * e.loaded / e.total, `Uploading… ${pct(e.loaded / e.total)}`);
  xhr.onload = () => {
    uploadXhr = null;
    let data = {}; try { data = JSON.parse(xhr.responseText); } catch {}
    if (xhr.status >= 300) return fail(data.detail || xhr.statusText);
    mediaUrl = URL.createObjectURL(file);
    poll(data.job_id);
  };
  xhr.onerror = () => { uploadXhr = null; fail("Network error while uploading."); };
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
      if (j.result?.meta?.source === "text") mediaUrl = null;
      else if (!mediaUrl) mediaUrl = `/api/jobs/${id}/media`;
      return render(j.result);
    }
    if (j.status === "error") return fail(j.error);
    if (j.status === "stopped") return fail(j.error || "Stopped.", "Analysis stopped.");
    if (j.stopping && !stopAt) { stopAt = Date.now(); $("#stop-job").disabled = true; $("#stop-job").textContent = "Stopping…"; }
    if (stopAt && !forced && Date.now() - stopAt > 45000) {
      // the current step hasn't let go after 45 s: shut the GPU worker down instead
      forced = true;
      fetch(`/api/jobs/${id}/stop?force=true`, { method: "POST" }).catch(() => {});
      $("#stage").textContent = "Still stopping: shutting the worker down…";
    }
    setTimeout(() => poll(id), 1500);
  } catch (e) { setTimeout(() => poll(id), 3000); }
}

$("#go-text").addEventListener("click", async () => {
  const text = $("#text-in").value.trim(); if (!text) return;
  show("#progress"); $("#stop-job").hidden = true; setProgress(0.3, "Running text models…");
  try {
    const r = await fetch("/api/analyze-text", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text, mode: mode() }) });
    const j = await r.json(); if (!r.ok) return fail(j.detail || r.statusText);
    mediaUrl = null; fromFile = false;
    if (j.meta?.job_id) { currentJob = j.meta.job_id; history.replaceState(null, "", `#job=${currentJob}`); }
    render(j);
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
  p.classList.toggle("audio-only", isAudioOnly(report.meta));
});

/* --------------------------------------------------------------- history */
function goHome() {
  history.replaceState(null, "", location.pathname);
  report = null; file = null; currentJob = null; input.value = "";
  $("#drop-text").innerHTML = "<strong>Choose a video</strong> or drag it here"; $("#go").disabled = true;
  ["#link-url", "#link-start", "#link-end"].forEach((s) => ($(s).value = "")); $("#link-audio").checked = false;
  const p = $("#player"); p.pause(); p.removeAttribute("src"); p.load();
  if (mediaUrl && mediaUrl.startsWith("blob:")) URL.revokeObjectURL(mediaUrl);
  mediaUrl = null; $(".media-card").hidden = false;
  show("#upload"); loadHistory(); loadInbox(); window.scrollTo({ top: 0 });
}

// Open a shared link's report in full. The original analysis if this server still has it (everything,
// editable); otherwise the copy stored with the link, with its video, read-only like a report file.
async function openShared(s, btn) {
  if (!s) return;
  const label = btn?.textContent; if (btn) { btn.disabled = true; btn.textContent = "Opening…"; }
  try {
    if (s.job_id) {
      const j = await fetch(`/api/jobs/${s.job_id}`);
      if (j.ok && (await j.json()).status === "done") { mediaUrl = null; return openJob(s.job_id); }
    }
    const r = await fetch(`/api/shares/${s.token}/report`); const rep = await r.json();
    if (!r.ok) throw new Error(rep.detail || r.statusText);
    currentJob = null; history.replaceState(null, "", location.pathname);
    if (mediaUrl && mediaUrl.startsWith("blob:")) URL.revokeObjectURL(mediaUrl);
    names = {}; spkFilter = null; fromFile = true;
    mediaUrl = s.has_video ? `/api/shares/${s.token}/media` : null;
    render(rep); window.scrollTo({ top: 0 });
  } catch (err) {
    alert("Couldn't open this report: " + err.message);
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = label; }
  }
}

function openJob(id) {
  mediaUrl = `/api/jobs/${id}/media`;
  show("#progress"); setProgress(0.05, "Opening saved analysis…");
  poll(id);
}

const PERSISTENT = /\.modal\.run$/.test(location.hostname);   // on Modal, reports are kept on a volume
if (PERSISTENT) {
  const notes = document.querySelectorAll("#history > p.muted.small");
  if (notes[0]) notes[0].textContent = "Reports are kept on Spectra's storage. Download the JSON report if you want your own copy.";
  if (notes[1]) notes[1].lastChild.textContent = " · every moment you marked Correct or False flag, with the second check's verdict.";
}
async function loadHistory() {
  try {
    const r = await fetch("/api/jobs"); if (!r.ok) return;
    const jobs = (await r.json()).jobs || [];
    $("#history-list").innerHTML = jobs.map((j) => {
      const when = j.created ? new Date(j.created * 1000).toLocaleString() : "";
      const right = j.status === "done" ? `<span class="pill ${esc(j.risk_level || "none")}">${j.risk_score ?? "–"}</span>`
        : j.status === "error" ? `<span class="muted small">failed</span>`
        : j.status === "stopped" ? `<span class="muted small">stopped</span>` : `<span class="muted small">${pct(j.progress || 0)}</span>`;
      const kind = j.source === "text" ? "Text" : j.duration ? fmt(j.duration) : "";
      return `<button class="hist" data-id="${esc(j.id)}"><span class="hist-main"><span class="name">${esc(j.filename || j.id)}</span><span class="muted small hist-when">${esc(when)}${kind ? " · " + esc(kind) : ""}</span></span>${right}</button>`;
    }).join("");
    $("#history-list").querySelectorAll(".hist").forEach((b) => b.addEventListener("click", () => openJob(b.dataset.id)));
    $("#history").hidden = !$("#upload").hidden ? !jobs.length : true;
  } catch {}
}

// open a job from the link (#job=…) so a refresh or the Back button never loses a report
const linked = (location.hash.match(/^#job=([0-9a-f]{12})$/) || [])[1];
if (linked) openJob(linked); else { loadHistory(); loadInbox(); }
window.addEventListener("hashchange", () => {
  const id = (location.hash.match(/^#job=([0-9a-f]{12})$/) || [])[1];
  if (id && id !== currentJob) openJob(id);
});
$("#dl").addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = (report.meta.filename || "text").replace(/\.[^.]+$/, "") + "-sentiment-report.json"; a.click();
});

/* -------------------------------------------------------------- credits */
fetch("/api/credits").then((r) => r.json()).then((c) => {
  $("#credits").innerHTML = (c.models || []).map((m) =>
    `<li><a href="${esc(m.url || "#")}" target="_blank" rel="noopener">${esc(m.model)}</a> — ${esc(m.license)}${m.attribution ? `. ${esc(m.attribution)}` : ""}</li>`).join("")
    + `<li>Licence profile: ${esc(c.license_profile)}</li>`;
}).catch(() => {});

/* ----------------------------------------------------- customer share links */
let shareCfg = null, sharePoll = null, listPoll = null, shareContact = null, reportShares = [];

const GENRE_NAMES = { commentary: "political commentary", speech: "speech / rally", interview: "interview", debate: "debate",
  sermon: "sermon", satire: "satire / comedy", vlog: "vlog" };

// A title a customer can read: no file extension, and no machine-made names like "62d67e9c816a…".
function niceTitle(name) {
  const s = String(name || "").replace(/\.[a-z0-9]{2,5}$/i, "");
  const [who, file] = s.includes(" — ") ? s.split(" — ", 2) : ["", s];
  const machine = !file || /^[0-9a-f_-]{16,}$/i.test(file.replace(/\s/g, "")) || /^(VID|IMG|AUD|PXL)[\s_-]?[\d_ -]+$/i.test(file) || /^WhatsApp (Video|Audio|Ptt)\b/i.test(file);
  const nice = machine ? "Video analysis" : file;
  return who ? `${who} — ${nice}` : nice;
}

// The customer behind this analysis, when it came from the upload page (their email is on the upload).
async function customerContact() {
  const src = report?.meta?.source_upload;
  if (!src) return null;
  if (src.email) return src;
  try {   // analysed before emails were kept on the report: look the upload up
    const j = await (await fetch("/api/intake/submissions")).json();
    const u = (j.submissions || []).find((x) => x.id === src.intake);
    return u ? { ...src, email: u.contact?.email, name: u.contact?.name } : src;
  } catch { return src; }
}

function customerMessage(s) {
  const hello = shareContact?.name ? `Hello ${shareContact.name},` : "Hello,";
  return `${hello}\n\nYour Spectra analysis report for "${s.title || "your file"}" is ready:\n${s.url}\n\n`
    + `The link works until ${fmtDate(s.expires_at)}. Before it opens, you'll be asked to agree to keep the report confidential.\n\nBest regards`;
}
const fmtDate = (s) => new Date(s * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });

async function shareConfig() {
  if (!shareCfg) { try { shareCfg = await (await fetch("/api/shares/config")).json(); } catch { shareCfg = { enabled: false, missing: ["server not reachable"] }; } }
  return shareCfg;
}

$("#share-btn").addEventListener("click", async () => {
  if (!report) return;
  const cfg = await shareConfig();
  $("#share-setup").hidden = cfg.enabled;
  const colabName = (k) => ({ VSA_R2_ACCOUNT_ID: "R2_ACCOUNT_ID", VSA_R2_ACCESS_KEY_ID: "R2_ACCESS_KEY_ID",
    VSA_R2_SECRET_ACCESS_KEY: "R2_SECRET_ACCESS_KEY", VSA_SHARE_BASE_URL: "SHARE_BASE_URL" }[k] || k);
  $("#share-setup").innerHTML = cfg.enabled ? "" : `Sharing isn't switched on yet. The app can't see these Colab secrets: <b>${(cfg.missing || []).map((k) => esc(colabName(k))).join(", ")}</b>.
    Check that each exists in the 🔑 Secrets panel with <b>Notebook access</b> on, that you are using the latest notebook (cell 2 prints “Customer share links: on”), then run cell 2 again.`;
  $("#share-form").hidden = !cfg.enabled;
  $("#sh-title").value = niceTitle(report.meta.filename);
  shareContact = await customerContact();
  if (shareContact && !$("#sh-recipient").value) $("#sh-recipient").value = shareContact.name || shareContact.client || shareContact.email || "";
  const canVideo = !!currentJob && !fromFile && report.meta.source !== "text";
  $("#sh-video").checked = canVideo; $("#sh-video").disabled = !canVideo;
  $("#sh-video").closest("label").title = canVideo ? "" : "This report was opened from a file, so the server doesn't have its video.";
  $("#sh-video-text").textContent = report.meta.has_video === false ? "Include the audio" : "Include the video";
  $("#sh-progress").hidden = true;
  $("#share-dlg").showModal();
  if (cfg.enabled) loadShares();
});

$("#share-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const minutes = Math.round(+$("#sh-n").value * +$("#sh-unit").value);
  if (!(minutes >= 5)) return;
  const body = { expires_in_minutes: minutes, include_video: $("#sh-video").checked, allow_download: $("#sh-dl").checked,
                 title: $("#sh-title").value.trim() || null, recipient: $("#sh-recipient").value.trim() || null,
                 kind: $("#sh-kind").value };
  if (currentJob && !fromFile) body.job_id = currentJob; else body.report = report;
  const same = reportShares.filter((s) => (s.status === "ready" || s.status === "uploading") && (s.kind || "full") === body.kind);
  if (same.length) {
    const what = body.kind === "transcript" ? "transcript-only link" : body.kind === "analysis" ? "analysis-only link" : "link";
    const n = same.length === 1 ? `A working ${what} for this report already exists` : `${same.length} working ${what}s for this report already exist`;
    if (!confirm(`${n} (see "Links for this analysis" below). Create another one?`)) return;
  }
  $("#sh-create").disabled = true;
  try {
    const r = await fetch("/api/shares", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const j = await r.json();
    if (!r.ok) throw new Error(j.detail || r.statusText);
    $("#sh-progress").hidden = false; $("#sh-progress").textContent = "Preparing the link…";
    watchShare(j.token);
  } catch (err) {
    $("#sh-progress").hidden = false; $("#sh-progress").textContent = "Couldn't create the link: " + err.message;
    $("#sh-create").disabled = false;
  }
});

function watchShare(token) {
  clearTimeout(sharePoll);
  const tick = async () => {
    try {
      const j = await (await fetch(`/api/shares/${token}`)).json();
      if (j.status === "uploading") { $("#sh-progress").textContent = `${j.stage || "Uploading"}…`; sharePoll = setTimeout(tick, 1500); return; }
      $("#sh-create").disabled = false;
      $("#sh-progress").textContent = j.status === "ready" ? (shareContact?.email ? "Link ready. Use Email or Open in Gmail below to send it to your customer." : "Link ready. Copy it below and send it to your customer.") : `Couldn't create the link: ${j.error || j.status}`;
      loadShares(token);
    } catch { sharePoll = setTimeout(tick, 3000); }
  };
  tick();
}

// opts.box: where to draw the list; opts.all: every link, not only this report's (home screen)
async function loadShares(highlight, opts = {}) {
  const box = $(opts.box || "#sh-list"), contact = opts.all ? null : shareContact;
  const reload = () => loadShares(undefined, opts);
  if (!opts.all) reportShares = [];
  try {
    const q = opts.all ? "" : currentJob && !fromFile ? `?job_id=${currentJob}` : "";
    const r = await fetch(`/api/shares${q}`); const j = await r.json();
    if (!r.ok) throw new Error(j.detail || r.statusText);
    let list = j.shares || [];
    if (!q && !opts.all) list = list.filter((s) => !s.job_id);
    if (!opts.all) reportShares = list;
    box.innerHTML = list.length ? list.map((s) => {
      const state = s.status === "ready" ? `Works until ${fmtDate(s.expires_at)}` : s.status === "expired" ? `Expired ${fmtDate(s.expires_at)}`
        : s.status === "uploading" ? `${esc(s.stage || "Uploading")}…` : `Failed: ${esc(s.error || "")}`;
      return `<div class="sh-item ${s.status}${s.token === highlight ? " new" : ""}" data-token="${esc(s.token)}">
        <div><b>${esc(s.title || "Report")}</b> <span class="muted small">· ${state}${s.recipient ? ` · for ${esc(s.recipient)}` : ""}${s.kind === "transcript" ? " · transcript only" : s.kind === "analysis" ? " · analysis only" : ""}${s.has_video ? " · with video" : " · no video"}${s.allow_download ? " · download on" : ""}</span></div>
        ${s.status === "ready" || s.status === "expired" ? `<div class="muted small">${s.accepted_at
          ? `Customer agreed to the terms ${fmtDate(s.accepted_at)} · opened ${s.views || 0}×${s.last_viewed_at ? `, last ${fmtDate(s.last_viewed_at)}` : ""}`
          : "Not opened yet"}</div>` : ""}
        ${s.status === "ready" ? `<div class="url"><input readonly value="${esc(s.url)}" aria-label="Share link"><button class="btn sh-copy">Copy</button></div>` : ""}
        <div class="acts">
          ${s.status === "ready" && contact?.email ? `<a class="btn primary sh-mail" target="_blank" rel="noopener">Email ${esc(contact.email)}</a><a class="btn ghost sh-gmail" target="_blank" rel="noopener">Open in Gmail</a>` : ""}
          ${opts.all && (s.status === "ready" || s.status === "expired") ? `<button class="btn primary sh-open">Open report</button>` : ""}
          ${s.status === "ready" ? `<button class="btn ghost sh-msg">Copy message</button>` : ""}
          ${s.status === "ready" || s.status === "expired" ? `<button class="btn ghost sh-extend">${s.status === "expired" ? "Reactivate" : "Change expiry"}</button>` : ""}
          ${s.status !== "uploading" ? `<button class="btn ghost sh-revoke">${s.status === "error" ? "Remove" : "Delete link"}</button>` : ""}
        </div></div>`;
    }).join("") : `<p class="muted small">None yet.</p>`;
    box.querySelectorAll(".sh-item").forEach((el) => {
      const t = el.dataset.token;
      const s = list.find((x) => x.token === t);
      if (s && s.status === "ready") {
        const subject = `Your Spectra report: ${s.title || "analysis"}`, body = customerMessage(s);
        const to = contact?.email || "";
        const mail = el.querySelector(".sh-mail"), gmail = el.querySelector(".sh-gmail");
        if (mail) mail.href = `mailto:${encodeURIComponent(to)}?subject=${encodeURIComponent(subject)}&body=${encodeURIComponent(body)}`;
        if (gmail) gmail.href = `https://mail.google.com/mail/?view=cm&fs=1&to=${encodeURIComponent(to)}&su=${encodeURIComponent(subject)}&body=${encodeURIComponent(body)}`;
        el.querySelector(".sh-msg")?.addEventListener("click", (ev) => copyText(body, ev.target));
      }
      el.querySelector(".sh-copy")?.addEventListener("click", async (ev) => {
        const inp = el.querySelector("input"); inp.select();
        try { await navigator.clipboard.writeText(inp.value); } catch { document.execCommand("copy"); }
        ev.target.textContent = "Copied"; setTimeout(() => (ev.target.textContent = "Copy"), 1500);
      });
      el.querySelector(".sh-open")?.addEventListener("click", (ev) => openShared(list.find((x) => x.token === t), ev.target));
      el.querySelector(".sh-extend")?.addEventListener("click", async () => {
        const v = prompt("Make the link work for how many more days from now? (e.g. 3, or 0.5 for 12 hours)", "3");
        if (v === null) return;
        const minutes = Math.round(parseFloat(v) * 1440);
        if (!(minutes >= 5)) return alert("Enter a number of days, at least 0.01.");
        const r = await fetch(`/api/shares/${t}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ expires_in_minutes: minutes }) });
        if (!r.ok) alert("Couldn't change it: " + ((await r.json()).detail || r.statusText));
        reload();
      });
      el.querySelector(".sh-revoke")?.addEventListener("click", async () => {
        if (!confirm("Delete this link? The customer won't be able to open it any more, and its copy of the video is removed.")) return;
        await fetch(`/api/shares/${t}`, { method: "DELETE" });
        reload();
      });
    });
    clearTimeout(listPoll);
    if (list.some((s) => s.status === "uploading")) listPoll = setTimeout(reload, 2000);
  } catch (err) {
    box.innerHTML = `<p class="muted small">Couldn't load links: ${esc(err.message)}</p>`;
  }
}

/* ------------------------------------------------- customer uploads (intake) */
var intakeOn = false, intakeCfg = null;   // var: show() may run before this line
var sharesOn = false;
fetch("/api/shares/config").then((r) => r.json()).then((c) => {
  sharesOn = !!c.enabled;
  if (!$("#upload").hidden) $("#all-shares").hidden = !sharesOn;
}).catch(() => {});
$("#all-shares-load").addEventListener("click", () => {
  $("#all-shares-load").textContent = "Refresh";
  loadShares(undefined, { box: "#all-shares-list", all: true });
});
const LANG_NAMES = { auto: "Detect automatically", ur: "Urdu", pa: "Punjabi", hi: "Hindi", en: "English", sd: "Sindhi", ps: "Pashto", ar: "Arabic", fa: "Persian", bn: "Bengali" };
const mb = (b) => b >= 1073741824 ? `${(b / 1073741824).toFixed(1)} GB` : `${Math.max(0.1, b / 1048576).toFixed(1)} MB`;

async function loadInbox() {
  try {
    if (!intakeCfg) intakeCfg = await (await fetch("/api/intake/config")).json();
    intakeOn = !!intakeCfg.enabled;
    if (!intakeOn) { $("#inbox").hidden = true; return; }
    const r = await fetch("/api/intake/submissions"); const j = await r.json();
    if (!r.ok) throw new Error(j.detail || r.statusText);
    const subs = j.submissions || [];
    $("#inbox-list").innerHTML = subs.length ? subs.map((u) => {
      const state = !u.job_id ? `<span class="pill low">new</span>`
        : u.job_status === "done" ? `<span class="pill none">analysed</span>`
        : u.job_status === "error" ? `<span class="pill high">failed</span>`
        : u.job_status === "stopped" ? `<span class="pill none">stopped</span>`
        : u.job_status ? `<span class="pill medium">analysing</span>` : `<span class="pill none">analysed earlier</span>`;
      const who = [u.contact?.name, u.contact?.organisation].filter(Boolean).map(esc).join(", ");
      const canOpen = u.job_id && u.job_status && !["error", "stopped"].includes(u.job_status);
      return `<div class="inbox-item" data-id="${esc(u.id)}" data-job="${esc(u.job_id || "")}">
        <div class="top"><span><b>${esc(u.client || "Customer")}</b> · <span class="file">${esc(u.filename)}</span></span>${state}</div>
        <div class="muted small">${mb(u.size || 0)} · uploaded ${u.uploaded_at ? fmtDate(u.uploaded_at) : ""} · ${esc(LANG_NAMES[u.language] || u.language || "")}${u.mode ? ` · ${esc(u.mode)}` : ""}${u.speakers ? ` · ${u.speakers} speakers` : ""}${u.genre && u.genre !== "auto" ? ` · ${esc(GENRE_NAMES[u.genre] || u.genre)}` : ""}${who ? ` · ${who}` : ""}${u.contact?.email ? ` · <a href="mailto:${esc(u.contact.email)}">${esc(u.contact.email)}</a>` : ""}${u.contact?.order ? ` · <b>order ${esc(u.contact.order)}</b>` : ""}</div>
        ${u.notes ? `<div class="notes">${esc(u.notes)}</div>` : ""}
        <div class="acts">
          ${canOpen ? `<button class="btn primary in-open">Open analysis</button>` : `<button class="btn primary in-go">${u.job_id ? "Analyze again" : "Analyze"}</button>`}
          ${canOpen ? `<button class="btn ghost in-go">Analyze again</button>` : ""}
          <button class="btn ghost in-del">Delete file</button>
        </div></div>`;
    }).join("") : `<p class="muted small">No uploads yet. Send customers your upload page: use <b>Copy upload link</b>.</p>`;
    $("#inbox-list").querySelectorAll(".inbox-item").forEach((el) => {
      const id = el.dataset.id;
      el.querySelector(".in-open")?.addEventListener("click", () => openJob(el.dataset.job));
      el.querySelector(".in-go")?.addEventListener("click", async (e) => {
        e.target.disabled = true;
        try {
          const r = await fetch(`/api/intake/submissions/${id}/analyze`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
          const j = await r.json(); if (!r.ok) throw new Error(j.detail || r.statusText);
          mediaUrl = null; openJob(j.job_id);
        } catch (err) { alert("Couldn't start: " + err.message); e.target.disabled = false; }
      });
      el.querySelector(".in-del")?.addEventListener("click", async () => {
        if (!confirm("Delete this customer file from storage? Analyses already made are kept.")) return;
        await fetch(`/api/intake/submissions/${id}`, { method: "DELETE" });
        loadInbox();
      });
    });
    $("#inbox").hidden = !$("#upload").hidden ? false : true;
  } catch (err) {
    $("#inbox-list").innerHTML = `<p class="muted small">Couldn't load customer uploads: ${esc(err.message)}</p>`;
  }
}
$("#inbox-refresh").addEventListener("click", loadInbox);

$("#link-btn").addEventListener("click", (e) => {
  if (!intakeCfg?.portal_url) return alert("Add a PORTAL_URL Colab secret (https://spectra-upload.vercel.app) and run cell 2 again.");
  copyText(intakeCfg.portal_url, e.target);
});

async function copyText(text, btn) {
  try { await navigator.clipboard.writeText(text); } catch {
    const t = document.createElement("textarea"); t.value = text; document.body.appendChild(t); t.select(); document.execCommand("copy"); t.remove();
  }
  const old = btn.textContent; btn.textContent = "Copied"; setTimeout(() => (btn.textContent = old), 1500);
}

/* -------------------------------------------------------------- PDF summary */
const makePdf = (transcriptOnly, analysisOnly = false) => async (e) => {
  if (!report) return;
  const btn = e.target; btn.disabled = true; const label = btn.textContent; btn.textContent = "Making PDF…";
  try {
    const contact = await customerContact();
    const title = niceTitle(report.meta.filename);
    const r = await fetch("/api/report/pdf", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ report, title, recipient: contact?.name || contact?.client || null, transcript_only: transcriptOnly, analysis_only: analysisOnly }) });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    const a = document.createElement("a"); a.href = URL.createObjectURL(await r.blob());
    a.download = title.replace(/[^\w\- ]+/g, "").trim().slice(0, 80) + (transcriptOnly ? " - transcript" : analysisOnly ? " - analysis" : "") + ".pdf"; a.click();
  } catch (err) { alert("Couldn't make the PDF: " + err.message); }
  finally { btn.disabled = false; btn.textContent = label; }
};
$("#pdf").addEventListener("click", makePdf(false));
$("#pdf-tx").addEventListener("click", makePdf(true));
$("#pdf-an").addEventListener("click", makePdf(false, true));
