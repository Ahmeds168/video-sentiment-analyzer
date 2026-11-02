/* Spectra secure upload: checks the upload code, then sends each file in 32 MB pieces to the
   spectra-view Worker, which stores it in private R2. This page holds no keys or secrets. */
(() => {
  const INTAKE = "https://spectra-view.ahmedalishah96.workers.dev";
  const MEDIA = [".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi", ".mpeg", ".mpg", ".3gp",
                 ".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac"];
  const PARALLEL = 3, RETRIES = 4;

  const $ = (s) => document.querySelector(s);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const size = (b) => b >= 1073741824 ? `${(b / 1073741824).toFixed(2)} GB` : `${(b / 1048576).toFixed(1)} MB`;
  const extOf = (n) => (String(n).toLowerCase().match(/\.[a-z0-9]{2,5}$/) || [""])[0];
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  let code = null, limits = null, items = [], uploading = false, cancelled = false;

  async function api(path, body) {
    const r = await fetch(INTAKE + path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    let j = {}; try { j = await r.json(); } catch {}
    if (!r.ok) throw Object.assign(new Error(j.error || `Something went wrong (${r.status}). Please try again.`), { status: r.status });
    return j;
  }

  /* ------------------------------------------------------------ step 1: code */
  const params = new URLSearchParams(location.search);
  if (params.get("code")) $("#code").value = params.get("code");

  $("#code-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const raw = $("#code").value.trim();
    if (!raw) return;
    $("#code-go").disabled = true; $("#code-msg").className = "small muted"; $("#code-msg").textContent = "Checking…";
    try {
      const j = await api("/u/check", { code: raw });
      code = j.code; limits = j;
      $("#code").value = code;
      history.replaceState(null, "", location.pathname);          // don't leave the code in the address bar
      $("#code-form").hidden = true; $("#up-form").hidden = false;
      const until = new Date(j.expires_at * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
      $("#welcome").innerHTML = `Upload code for <b>${esc(j.client)}</b> · ${j.files_left} file${j.files_left === 1 ? "" : "s"} left · up to ${j.max_mb >= 1024 ? (j.max_mb / 1024).toFixed(j.max_mb % 1024 ? 1 : 0) + " GB" : j.max_mb + " MB"} each · valid until ${esc(until)}`;
      $("#email").focus();
    } catch (err) {
      $("#code-msg").className = "small err"; $("#code-msg").textContent = err.message;
    } finally { $("#code-go").disabled = false; }
  });
  if ($("#code").value) $("#code-form").requestSubmit();

  /* ------------------------------------------------------- step 2: the files */
  function checkFile(f) {
    if (!MEDIA.includes(extOf(f.name))) return "Not a video or audio file, so it can't be sent.";
    if (f.type && !/^(video|audio)\//.test(f.type) && f.type !== "application/octet-stream") return "Not a video or audio file, so it can't be sent.";
    if (f.size === 0) return "This file is empty.";
    if (f.size > limits.max_mb * 1048576) return `Too large: files can be up to ${size(limits.max_mb * 1048576)}.`;
    return null;
  }

  function addFiles(list) {
    for (const f of list) {
      if (items.some((x) => x.file.name === f.name && x.file.size === f.size && x.state !== "done")) continue;
      items.push({ file: f, error: checkFile(f), state: "ready", pct: 0, ref: null });
    }
    const usable = items.filter((x) => !x.error && x.state !== "done");
    if (usable.length > limits.files_left) {
      usable.slice(limits.files_left).forEach((x) => (x.error = `Your code allows ${limits.files_left} more file${limits.files_left === 1 ? "" : "s"}.`));
    }
    render();
  }

  function render() {
    $("#file-list").innerHTML = items.map((x, i) => {
      const cls = x.error || x.state === "failed" ? "bad" : x.state === "done" ? "ok" : "";
      const state = x.error ? esc(x.error) : x.state === "done" ? `Sent · reference ${esc(x.ref)}`
        : x.state === "uploading" ? `${Math.floor(x.pct * 100)}%` : x.state === "failed" ? esc(x.msg || "Failed") : size(x.file.size);
      return `<div class="up-file ${cls}"><div class="head"><span class="name">${esc(x.file.name)}</span>
        <span><span class="state">${state}</span>${!uploading && x.state !== "done" ? `<button type="button" class="x" data-i="${i}" aria-label="Remove ${esc(x.file.name)}">×</button>` : ""}</span></div>
        ${x.state === "uploading" || x.state === "done" ? `<div class="bar"><div style="width:${Math.floor(x.pct * 100)}%"></div></div>` : ""}</div>`;
    }).join("");
    $("#file-list").querySelectorAll(".x").forEach((b) => b.addEventListener("click", () => { items.splice(+b.dataset.i, 1); items.forEach((x) => { if (x.error && x.error.startsWith("Your code allows")) x.error = null; }); addFiles([]); }));
    updateButton();
  }

  function sendable() { return items.filter((x) => !x.error && (x.state === "ready" || x.state === "failed")); }

  function updateButton() {
    const n = sendable().length;
    const ok = n > 0 && $("#c-rights").checked && $("#c-terms").checked && /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test($("#email").value.trim());
    $("#up-go").disabled = uploading || !ok;
    $("#up-go").textContent = uploading ? "Uploading…" : n ? `Upload ${n} file${n === 1 ? "" : "s"}` : "Upload";
    $("#up-msg").className = "small muted";
    $("#up-msg").textContent = !uploading && n && !ok ? "Enter your email and tick both boxes to upload." : "";
  }

  const drop = $("#drop"), input = $("#files");
  input.addEventListener("change", () => { addFiles(input.files); input.value = ""; });
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => addFiles(e.dataTransfer.files));
  ["#c-rights", "#c-terms", "#email"].forEach((s) => $(s).addEventListener("input", updateButton));
  ["#c-rights", "#c-terms"].forEach((s) => $(s).addEventListener("change", updateButton));

  /* ------------------------------------------------------------------ upload */
  function putPart(url, blob, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("PUT", url);
      xhr.setRequestHeader("X-Upload-Code", code);
      xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded);
      xhr.onload = () => {
        let j = {}; try { j = JSON.parse(xhr.responseText); } catch {}
        xhr.status === 200 ? resolve(j) : reject(Object.assign(new Error(j.error || `Upload error ${xhr.status}`), { status: xhr.status }));
      };
      xhr.onerror = () => reject(new Error("Network problem"));
      xhr.send(blob);
    });
  }

  async function sendFile(x) {
    x.state = "uploading"; x.pct = 0; x.msg = null; render();
    const f = x.file;
    const st = await api("/u/start", {
      code, file: { name: f.name, size: f.size, type: f.type }, language: $("#lang").value, speakers: +$("#spk").value,
      notes: $("#notes").value, consent: true,
      contact: { name: $("#name").value, email: $("#email").value.trim(), organisation: $("#org").value },
    });
    x.id = st.id;
    const sent = new Array(st.parts).fill(0), parts = [];
    let next = 1;
    const worker = async () => {
      while (next <= st.parts && !cancelled) {
        const n = next++;
        const blob = f.slice((n - 1) * st.part_size, Math.min(n * st.part_size, f.size));
        for (let attempt = 1; ; attempt++) {
          try {
            const r = await putPart(`${INTAKE}/u/part/${st.id}/${n}`, blob, (loaded) => {
              sent[n - 1] = loaded; x.pct = Math.min(0.99, sent.reduce((a, b) => a + b, 0) / f.size); render();
            });
            parts.push({ n, etag: r.etag }); sent[n - 1] = blob.size;
            break;
          } catch (err) {
            if (cancelled || attempt >= RETRIES || (err.status && err.status < 500 && err.status !== 429)) throw err;
            sent[n - 1] = 0;
            await sleep(1000 * 2 ** attempt);
          }
        }
      }
    };
    try {
      await Promise.all(Array.from({ length: Math.min(PARALLEL, st.parts) }, worker));
      if (cancelled) throw new Error("Cancelled");
      const done = await api(`/u/complete/${st.id}`, { code, parts });
      x.state = "done"; x.pct = 1; x.ref = done.reference;
      limits.files_left = done.files_left;
    } catch (err) {
      api(`/u/abort/${st.id}`, { code }).catch(() => {});
      throw err;
    }
  }

  $("#up-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const queue = sendable();
    if (!queue.length || $("#up-go").disabled) return;
    uploading = true; cancelled = false; $("#up-cancel").hidden = false;
    document.querySelectorAll("#up-form input, #up-form select, #up-form textarea").forEach((el) => (el.disabled = true));
    updateButton();
    for (const x of queue) {
      if (cancelled) break;
      try { await sendFile(x); }
      catch (err) {
        x.state = "failed"; x.msg = cancelled ? "Cancelled" : err.message;
        x.retry = !cancelled && !(err.status && err.status < 500 && err.status !== 429);   // network trouble, not a refusal
        if (!x.retry && !cancelled) { x.error = err.message; x.state = "ready"; }          // refused: show why, don't retry
        if (err.status === 403) cancelled = true;
      }
      render();
    }
    uploading = false; $("#up-cancel").hidden = true;
    document.querySelectorAll("#up-form input, #up-form select, #up-form textarea").forEach((el) => (el.disabled = false));
    render();
    const sent = items.filter((x) => x.state === "done");
    const retry = items.some((x) => x.state === "failed");
    if (sent.length && !retry) finish(sent, items.filter((x) => x.error));
    else if (retry) {
      $("#up-msg").className = "small err";
      $("#up-msg").textContent = "Some files didn't finish uploading. Check your connection and press Upload again to retry them.";
    }
  });

  $("#up-cancel").addEventListener("click", () => { cancelled = true; $("#up-cancel").hidden = true; });

  function finish(sent, refused = []) {
    $("#up-form").hidden = true; $("#done").hidden = false;
    $("#done-list").innerHTML = sent.map((x) => `<li>${esc(x.file.name)} <span class="muted">· reference ${esc(x.ref)}</span></li>`).join("")
      + refused.map((x) => `<li class="err">${esc(x.file.name)} <span>· not sent: ${esc(x.error)}</span></li>`).join("");
    $("#more").hidden = !(limits.files_left > 0);
  }
  $("#more").addEventListener("click", () => {
    items = items.filter((x) => x.state !== "done" && !x.error);
    $("#done").hidden = true; $("#up-form").hidden = false;
    $("#welcome").innerHTML = $("#welcome").innerHTML.replace(/\d+ files? left/, `${limits.files_left} file${limits.files_left === 1 ? "" : "s"} left`);
    render();
  });

  window.addEventListener("beforeunload", (e) => { if (uploading) { e.preventDefault(); e.returnValue = ""; } });
})();
