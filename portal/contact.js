// Contact form: sends the message to the Spectra Worker, which stores it privately and alerts Ahmed.
(() => {
  const API = "https://spectra-view.ahmedalishah96.workers.dev/u/contact";
  const $ = (s) => document.querySelector(s);
  const form = $("#contact-form"), status = $("#c-status"), send = $("#c-send");
  const topic = new URLSearchParams(location.search).get("topic");
  if (topic && [...$("#c-topic").options].some((o) => o.value === topic)) $("#c-topic").value = topic;

  const say = (text, kind) => { status.textContent = text; status.className = `small ${kind || ""}`; };

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const email = $("#c-email").value.trim(), message = $("#c-msg").value.trim();
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) return say("Please enter a valid email address so we can reply.", "err");
    if (message.length < 5) return say("Please write a short message.", "err");
    send.disabled = true; say("Sending…");
    try {
      const r = await fetch(API, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ topic: $("#c-topic").value, email, name: $("#c-name").value.trim(),
                               reference: $("#c-ref").value.trim(), message, website: $("#c-web").value }),
      });
      const j = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(j.error || `Something went wrong (${r.status}). Please try again.`);
      form.reset();
      say(`Thank you, your message arrived. Reference ${j.reference}. We'll reply to ${email}.`, "ok");
    } catch (err) {
      say(err.message || "Couldn't send. Please check your connection and try again.", "err");
    } finally {
      send.disabled = false;
    }
  });
})();
