// Phone alerts: one visit alert per browser session, plus key actions. Opening any page
// with ?notrack=1 once stops alerts from this browser (?notrack=0 turns them back on).
window.spectraPing = (() => {
  const INTAKE = "https://spectra-view.ahmedalishah96.workers.dev";
  let muted = false;
  try {
    const q = new URLSearchParams(location.search).get("notrack");
    if (q === "1") localStorage.setItem("va-notrack", "1");
    if (q === "0") localStorage.removeItem("va-notrack");
    muted = localStorage.getItem("va-notrack") === "1" || /^(localhost|127\.)/.test(location.hostname);
  } catch {}
  const send = (event) => {
    if (muted) return;
    try {
      fetch(INTAKE + "/u/ping", { method: "POST", keepalive: true, headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: location.pathname, ref: document.referrer, event }) }).catch(() => {});
    } catch {}
  };
  try { if (!sessionStorage.getItem("spectraVisit")) { sessionStorage.setItem("spectraVisit", "1"); send("visit"); } } catch {}
  return send;
})();
