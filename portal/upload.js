/* Spectra upload page: sends one video or audio file in 32 MB pieces to the spectra-view Worker,
   which checks it and stores it in private R2. This page holds no keys or secrets. */
(() => {
  const INTAKE = "https://spectra-view.ahmedalishah96.workers.dev";
  const MEDIA = [".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi", ".mpeg", ".mpg", ".3gp",
                 ".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac"];
  const PARALLEL = 3, RETRIES = 4;

  const $ = (s) => document.querySelector(s);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const pct = (x) => `${Math.floor((x || 0) * 100)}%`;
  const size = (b) => b >= 1073741824 ? `${(b / 1073741824).toFixed(2)} GB` : `${(b / 1048576).toFixed(1)} MB`;
  const extOf = (n) => (String(n).toLowerCase().match(/\.[a-z0-9]{2,5}$/) || [""])[0];
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const mode = () => document.querySelector("input[name=mode]:checked").value;
  let byOrder = false;   // Fiverr / Upwork buyers give an order number instead of an email
  const emailOk = () => byOrder ? $("#order").value.trim().replace(/[^\w#\- ]/g, "").length >= 3
    : /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test($("#email").value.trim());

  let file = null, maxMb = 2048, uploading = false, cancelled = false, current = null;
  const code = new URLSearchParams(location.search).get("code") || null;   // optional, for customers given a larger allowance

  function show(id) { ["#upload", "#progress", "#error", "#done"].forEach((s) => ($(s).hidden = s !== id)); }
  function setProgress(f, stage) { $("#bar-fill").style.width = pct(f); $("#pct").textContent = pct(f); $("#stage").textContent = stage; }
  function fail(msg) {
    show("#error");
    $("#error").innerHTML = `<strong>Upload failed.</strong> ${esc(msg)} <p><button class="btn" id="err-back">Back</button></p>`;
    $("#err-back").addEventListener("click", () => show("#upload"));
  }

  async function api(path, body) {
    const r = await fetch(INTAKE + path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    let j = {}; try { j = await r.json(); } catch {}
    if (!r.ok) throw Object.assign(new Error(j.error || `Something went wrong (${r.status}). Please try again.`), { status: r.status });
    return j;
  }

  // limits for this visitor (or for an upload code in the link)
  api("/u/check", code ? { code } : {}).then((j) => {
    maxMb = j.max_mb;
    $("#drop-hint").textContent = `Video: MP4, MOV, MKV, WEBM, AVI · Audio: MP3, WAV, M4A, OGG, FLAC, AAC · up to ${size(maxMb * 1048576)}`;
    if (j.note) $("#drop-hint").textContent = j.note;
  }).catch((e) => { if (code) $("#drop-hint").textContent = e.message; });

  /* --------------------------------------------------------------- the file */
  function problem(f) {
    if (!MEDIA.includes(extOf(f.name))) return "Only video and audio files can be uploaded.";
    if (f.type && !/^(video|audio)\//.test(f.type) && f.type !== "application/octet-stream") return "Only video and audio files can be uploaded.";
    if (f.size === 0) return "This file is empty.";
    if (f.size > maxMb * 1048576) return `This file is too large: files can be up to ${size(maxMb * 1048576)}.`;
    return null;
  }

  function pick(f) {
    if (!f) return;
    const bad = problem(f);
    file = bad ? null : f;
    $("#drop-text").innerHTML = bad ? `<strong class="err-text">${esc(bad)}</strong>` : `<strong>${esc(f.name)}</strong> · ${size(f.size)}`;
    update();
  }

  function update() {
    $("#go").disabled = uploading || !file || !emailOk() || !$("#ok").checked;
    $("#go").title = !file ? "Choose a video or audio file first" : !emailOk() ? (byOrder ? "Enter your order number" : "Enter your email") : !$("#ok").checked ? "Tick the box to confirm" : "";
  }

  const drop = $("#drop"), input = $("#file");
  input.addEventListener("change", () => { pick(input.files[0]); input.value = ""; });
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => pick(e.dataTransfer.files[0]));
  $("#email").addEventListener("input", update);
  $("#order").addEventListener("input", update);
  $("#order-toggle").addEventListener("click", (e) => {
    e.preventDefault();
    byOrder = !byOrder;
    $("#email-box").hidden = byOrder; $("#order-box").hidden = !byOrder;
    e.target.textContent = byOrder ? "Use email instead" : "Ordered on Fiverr or Upwork? Enter your order number instead of an email.";
    (byOrder ? $("#order") : $("#email")).focus();
    update();
  });
  if (/^(fiverr|upwork)$/i.test(new URLSearchParams(location.search).get("via") || "")) $("#order-toggle").click();
  $("#ok").addEventListener("change", update);
  try { const saved = localStorage.getItem("spectra-lang"); if (saved && $("#lang").querySelector(`option[value="${saved}"]`)) $("#lang").value = saved; } catch {}
  $("#lang").addEventListener("change", () => { try { localStorage.setItem("spectra-lang", $("#lang").value); } catch {} });

  // the plan the customer picked goes at the top of the note, so the Inbox shows it
  const withPlan = () => {
    const plan = $("#plan").value, note = $("#notes").value.trim();
    return (plan ? `Plan: ${plan}` + (note ? "\n" : "") : "") + note;
  };

  /* ----------------------------------------------------------------- upload */
  function putPart(url, blob, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      current = xhr;
      xhr.open("PUT", url);
      if (code) xhr.setRequestHeader("X-Upload-Code", code);
      xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded);
      xhr.onload = () => {
        let j = {}; try { j = JSON.parse(xhr.responseText); } catch {}
        xhr.status === 200 ? resolve(j) : reject(Object.assign(new Error(j.error || `Upload error ${xhr.status}`), { status: xhr.status }));
      };
      xhr.onerror = () => reject(new Error("Network problem. Check your connection and try again."));
      xhr.onabort = () => reject(new Error("Cancelled"));
      xhr.send(blob);
    });
  }

  $("#go").addEventListener("click", async () => {
    if (!file || $("#go").disabled) return;
    const f = file;
    uploading = true; cancelled = false; update();
    show("#progress"); setProgress(0, "Starting upload…");
    let st = null;
    try {
      window.spectraPing?.("start");
      st = await api("/u/start", {
        code, mode: mode(), language: $("#lang").value, speakers: +$("#spk").value, genre: $("#genre").value, notes: withPlan(), consent: true,
        file: { name: f.name, size: f.size, type: f.type },
        contact: byOrder ? { name: $("#name").value, order: $("#order").value.trim() } : { name: $("#name").value, email: $("#email").value.trim() },
      });
      const sent = new Array(st.parts).fill(0), parts = [];
      let next = 1;
      const worker = async () => {
        while (next <= st.parts && !cancelled) {
          const n = next++;
          const blob = f.slice((n - 1) * st.part_size, Math.min(n * st.part_size, f.size));
          for (let attempt = 1; ; attempt++) {
            try {
              const r = await putPart(`${INTAKE}/u/part/${st.id}/${n}`, blob, (loaded) => {
                sent[n - 1] = loaded;
                setProgress(Math.min(0.99, sent.reduce((a, b) => a + b, 0) / f.size), `Uploading ${f.name} · ${size(f.size)}`);
              });
              parts.push({ n, etag: r.etag }); sent[n - 1] = blob.size;
              break;
            } catch (err) {
              if (cancelled || attempt >= RETRIES || (err.status && err.status < 500 && err.status !== 429)) throw err;
              sent[n - 1] = 0;
              setProgress(sent.reduce((a, b) => a + b, 0) / f.size, "Connection hiccup, retrying…");
              await sleep(1000 * 2 ** attempt);
            }
          }
        }
      };
      await Promise.all(Array.from({ length: Math.min(PARALLEL, st.parts) }, worker));
      if (cancelled) throw new Error("Cancelled");
      setProgress(0.995, "Checking the file…");
      const done = await api(`/u/complete/${st.id}`, { code, parts });
      show("#done");
      $("#done-text").innerHTML = `<b>${esc(f.name)}</b> · reference <span class="mono">${esc(done.reference)}</span>. ` + (byOrder
        ? `Your report will be delivered in your order <b>${esc($("#order").value.trim())}</b> when the analysis is ready.`
        : `We'll email a private link to your report to <b>${esc($("#email").value.trim())}</b> when the analysis is ready.`);
      $("#again").hidden = !(done.files_left > 0);
    } catch (err) {
      if (st) api(`/u/abort/${st.id}`, { code }).catch(() => {});
      if (cancelled) show("#upload"); else fail(err.message);
    } finally {
      uploading = false; update();
    }
  });

  $("#cancel").addEventListener("click", () => { cancelled = true; current?.abort(); });
  $("#again").addEventListener("click", () => {
    file = null; $("#drop-text").innerHTML = "<strong>Choose a video or audio file</strong> or drag it here"; $("#notes").value = "";
    show("#upload"); update();
  });
  window.addEventListener("beforeunload", (e) => { if (uploading) { e.preventDefault(); e.returnValue = ""; } });
})();
