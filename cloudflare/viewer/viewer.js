/* Spectra customer viewer: loads one shared report, read-only. Rendering lives in report.js. */
const TOKEN = location.pathname.split("/")[2] || "";
const base = `/r/${encodeURIComponent(TOKEN)}`;

function show(id) {
  ["#loading", "#error", "#results"].forEach((s) => { const el = $(s); if (el) el.hidden = s !== id; });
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

    const rr = await fetch(`${base}/report`, { cache: "no-store" });
    if (!rr.ok) return stop("The report couldn't be loaded.", "Please refresh the page in a minute.");
    const r = await rr.json();

    if (info.title) { r.meta.filename = info.title; document.title = `${info.title} · Spectra`; }
    mediaUrl = info.has_video ? `${base}/video` : null;
    $("#dl").hidden = !info.allow_download;
    const until = new Date(info.expires_at * 1000);
    $("#expires").textContent = `Available until ${until.toLocaleString([], { dateStyle: "medium", timeStyle: "short" })}`;

    render(r);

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

$("#dl").addEventListener("click", () => {
  if (!report) return;
  const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = (report.meta.filename || "report").replace(/\.[^.]+$/, "").replace(/[^\w\- ]+/g, "") + "-report.json"; a.click();
});

load();
