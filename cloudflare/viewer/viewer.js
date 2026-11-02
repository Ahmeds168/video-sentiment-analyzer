/* Spectra customer viewer: loads one shared report, read-only. Rendering lives in report.js. */
const TOKEN = location.pathname.split("/")[2] || "";
const base = `/r/${encodeURIComponent(TOKEN)}`;

function show(id) {
  ["#loading", "#error", "#gate", "#results"].forEach((s) => { const el = $(s); if (el) el.hidden = s !== id; });
}

function stop(title, msg) {
  const p = $("#player"); if (p) { p.pause(); p.removeAttribute("src"); p.load(); }
  show("#error");
  $("#error").innerHTML = `<strong>${esc(title)}</strong> ${esc(msg)}`;
}

async function load() {
  try {
    const ir = await fetch(`${base}/info`, { cache: "no-store" });
    if (ir.status === 410) return stop("This link has expired.", "Ask the person who sent it for a new link.");
    if (!ir.ok) return stop("This link isn't valid.", "Check that you opened the whole link, or ask for a new one.");
    const info = await ir.json();
    $("#expires").textContent = `Available until ${new Date(info.expires_at * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" })}`;
    if (!info.accepted) await agree(info);

    const rr = await fetch(`${base}/report`, { cache: "no-store" });
    if (!rr.ok) return stop("The report couldn't be loaded.", "Please refresh the page in a minute.");
    const r = await rr.json();

    if (info.title) { r.meta.filename = info.title; document.title = `${info.title} · Spectra`; }
    mediaUrl = info.has_video ? `${base}/video` : null;
    $("#dl").hidden = !info.allow_download;
    const until = new Date(info.expires_at * 1000);
    $("#expires").textContent = `Available until ${until.toLocaleString([], { dateStyle: "medium", timeStyle: "short" })}`;

    render(r);
    protect(info);

    $("#credits").innerHTML = (r.meta.credits || []).map((m) =>
      `<li><a href="${esc(m.url || "#")}" target="_blank" rel="noopener noreferrer">${esc(m.model)}</a> — ${esc(m.license)}${m.attribution ? `. ${esc(m.attribution)}` : ""}</li>`).join("");

    // close the view when the link runs out while the page is open
    const ms = until - Date.now();
    if (ms < 2 ** 31 - 1) setTimeout(() => stop("This link has expired.", "Ask the person who sent it for a new link."), Math.max(0, ms));
  } catch (e) {
    console.error(e);
    stop("The report couldn't be loaded.", "Check your connection and refresh the page.");
  }
}

/* ------------------------------------------------------- confidentiality */
function agree(info) {
  $("#gate-title").textContent = info.title || "Analysis report";
  $("#gate-for").textContent = info.recipient ? `Prepared for ${info.recipient}.` : "";
  show("#gate");
  const ok = $("#gate-ok"), go = $("#gate-go");
  ok.addEventListener("change", () => (go.disabled = !ok.checked));
  return new Promise((resolve) => {
    go.addEventListener("click", async () => {
      go.disabled = true; go.textContent = "Opening…";
      const r = await fetch(`${base}/accept`, { method: "POST", cache: "no-store" }).catch(() => null);
      if (!r || !r.ok) { go.disabled = false; go.textContent = "View report"; return alert("Couldn't continue. Please check your connection and try again."); }
      show("#loading");
      resolve();
    });
  });
}

/* ------------------------------------------------------------- protection */
// No web page can stop screenshots or a phone camera. These measures stop casual copying, saving
// and printing, and stamp every screen with who the report was sent to, so leaks can be traced.
function watermarkText(info) {
  const who = info.recipient ? `For ${info.recipient}` : "Confidential";
  return `${who} · ${info.ref} · ${new Date().toLocaleDateString([], { dateStyle: "medium" })}`;
}

function watermark(info) {
  const text = esc(watermarkText(info));
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="420" height="220"><text x="20" y="130" transform="rotate(-24 210 110)" font-family="Inter, Arial, sans-serif" font-size="17" font-weight="600" fill="rgba(128,128,128,0.16)">${text}</text></svg>`;
  const bg = `url("data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}")`;
  let layer = $("#wm");
  if (!layer) { layer = document.createElement("div"); layer.id = "wm"; layer.setAttribute("aria-hidden", "true"); document.body.appendChild(layer); }
  layer.style.backgroundImage = bg;     // covers the whole page, the video included
  $("#confidential").textContent = info.recipient
    ? `Confidential report prepared for ${info.recipient}. Copying, recording or sharing it is not permitted.`
    : "Confidential report. Copying, recording or sharing it is not permitted.";
}

function protect(info) {
  watermark(info);
  // put the watermark back if someone deletes it in the browser's developer tools
  new MutationObserver(() => { if (!document.getElementById("wm")) watermark(info); })
    .observe(document.body, { childList: true });

  const p = $("#player");
  if (p) {
    p.setAttribute("controlsList", "nodownload noremoteplayback");
    p.disablePictureInPicture = true;
    p.setAttribute("disableRemotePlayback", "");
  }
  const block = (e) => { e.preventDefault(); return false; };
  ["contextmenu", "copy", "cut", "dragstart", "selectstart"].forEach((ev) =>
    document.addEventListener(ev, (e) => { if (!e.target.closest?.("input, textarea")) block(e); }));
  document.addEventListener("keydown", (e) => {
    const k = e.key.toLowerCase(), mod = e.ctrlKey || e.metaKey;
    if ((mod && ["s", "p", "u", "c", "a"].includes(k)) || k === "f12" ||
        (mod && e.shiftKey && ["i", "j", "c"].includes(k)) || (e.metaKey && e.altKey && ["i", "j", "c", "u"].includes(k))) {
      block(e);
    }
  });
}

$("#dl").addEventListener("click", () => {
  if (!report) return;
  const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = (report.meta.filename || "report").replace(/\.[^.]+$/, "").replace(/[^\w\- ]+/g, "") + "-report.json"; a.click();
});

load();
