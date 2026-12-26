// Home page personalisation. Shows each visitor the headline and "who it's for" card that fit them,
// chosen by a ?for= link or by the type of video they picked before. Everything stays in the
// visitor's own browser (localStorage), and only after they accept; nothing is sent to a server.
(function () {
  var KEY = "spectra_interest", CONSENT = "spectra_consent";
  var SEGMENTS = [
    { id: "newsroom", label: "journalists and fact-checkers", params: ["newsroom", "journalist", "journalism", "factcheck", "fact-check", "media"], genres: ["commentary", "speech", "interview", "debate"],
      h1: "Find any quote in hours of Urdu footage, with the exact timestamp",
      usp: "Spectra turns Urdu, Hindi and Punjabi interviews, speeches and talk shows into one speaker-labelled, searchable English transcript. Flagged claims come with the timestamp and a note on whether the speaker was quoting someone, then a person checks the report." },
    { id: "pr", label: "PR, influencer and brand-safety teams", params: ["pr", "brand", "brands", "agency", "influencer", "brandsafety"], genres: ["vlog", "satire"],
      h1: "Check a creator's Urdu video for reputational risk before you sponsor it",
      usp: "Spectra reads a creator's or spokesperson's Urdu, Hindi or Punjabi video, flags harmful or controversial statements with the timestamp and context, and separates their own view from quoting someone else. A person checks every report before you see it." },
    { id: "creator", label: "YouTubers and podcasters", params: ["creator", "creators", "podcast", "podcaster", "youtube", "youtuber"], genres: [],
      h1: "Turn your Urdu or Punjabi episode into a searchable English transcript",
      usp: "Upload a video or podcast and get a transcript split by speaker, ready for subtitles, show notes and clips. Jump to any moment by searching a word or name, in English or the original language." },
    { id: "teams", label: "teams and HR", params: ["teams", "team", "hr", "meeting", "meetings", "zoom"], genres: [],
      h1: "Find who said what in a recorded meeting, even in mixed Urdu and English",
      usp: "Upload a Zoom, Google Meet or Teams recording and get a speaker-labelled transcript you can search by word, name or speaker. Your recording is deleted within 14 days." }
  ];

  function load() { try { var s = JSON.parse(localStorage.getItem(KEY) || "{}"); s.scores = s.scores || {}; return s; } catch (e) { return { scores: {} }; } }
  function save(s) { try { localStorage.setItem(KEY, JSON.stringify(s)); } catch (e) { /* storage blocked: the page stays the same for everyone */ } }
  function event(name, data) {
    window.va = window.va || function () { (window.vaq = window.vaq || []).push(arguments); };
    try { window.va("event", Object.assign({ name: name }, data || {})); } catch (e) {}
  }
  function byId(id) { for (var i = 0; i < SEGMENTS.length; i++) if (SEGMENTS[i].id === id) return SEGMENTS[i]; return null; }

  function consent() { try { return localStorage.getItem(CONSENT); } catch (e) { return null; } }
  function setConsent(v) { try { localStorage.setItem(CONSENT, v); } catch (e) {} }
  var want = (new URLSearchParams(location.search).get("for") || "").toLowerCase();
  var store = { scores: {} };

  function pick() {
    if (store.pinned === "none") return null;
    if (store.pinned) return byId(store.pinned);
    var best = null, top = 0;   // learned from past visits: needs at least 2 signals
    SEGMENTS.forEach(function (s) { var n = store.scores[s.id] || 0; if (n > top) { top = n; best = s; } });
    return top >= 2 ? best : null;
  }

  function apply(seg) {
    var h1 = document.getElementById("hero-h"), usp = document.getElementById("hero-usp");
    if (!h1 || !usp) return;
    h1.textContent = seg.h1; usp.textContent = seg.usp;
    var grid = document.querySelector(".who-grid");
    var card = grid && grid.querySelector('[data-seg="' + seg.id + '"]');
    if (card) { card.classList.add("pz-match"); grid.insertBefore(card, grid.firstChild); }
    var bar = document.getElementById("pz-bar");
    if (!bar) return;
    bar.querySelector("span").textContent = "Showing what matters for " + seg.label + ".";
    bar.hidden = false;
    document.getElementById("pz-reset").onclick = function () {
      var s = load(); s.pinned = "none"; save(s);
      event("personalised_reset", { segment: seg.id });
      var u = new URL(location.href); u.searchParams.delete("for"); location.href = u.pathname + u.search + u.hash;
    };
    document.getElementById("pz-off").onclick = function () {
      try { localStorage.removeItem(KEY); } catch (e) {}
      setConsent("no");
      var u = new URL(location.href); u.searchParams.delete("for"); location.href = u.pathname + u.search + u.hash;
    };
    event("personalised_view", { segment: seg.id, source: want ? "link" : (store.pinned ? "saved" : "learned") });
  }

  function personalise() {
    store = load();
    if (want) {
      store.pinned = null;
      SEGMENTS.forEach(function (s) { if (s.params.indexOf(want) !== -1) store.pinned = s.id; });
      if (want === "all" || want === "none") store.pinned = "none";
      save(store);
    }
    // The type of video picked in the upload form is a signal of who the visitor is.
    document.addEventListener("change", function (e) {
      if (!e.target || e.target.id !== "genre") return;
      var s = load();
      SEGMENTS.forEach(function (seg) { if (seg.genres.indexOf(e.target.value) !== -1) s.scores[seg.id] = (s.scores[seg.id] || 0) + 1; });
      save(s);
    });
    var seg = pick(); if (seg) apply(seg);
  }

  function run() {
    var c = consent();
    if (c === "yes") return personalise();
    if (c === "no") return;
    var box = document.getElementById("pz-consent");   // no choice yet: ask, store nothing until they accept
    if (!box) return;
    box.hidden = false;
    document.getElementById("pz-accept").onclick = function () { setConsent("yes"); box.hidden = true; personalise(); };
    document.getElementById("pz-decline").onclick = function () { setConsent("no"); box.hidden = true; };
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", run); else run();
})();
