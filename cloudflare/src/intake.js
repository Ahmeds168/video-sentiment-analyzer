// Customer uploads ("intake") for Spectra.
//
// The upload website (portal/, on Vercel) has no keys and no storage of its own. It sends each file to
// this Worker in fixed-size pieces, and the Worker writes them straight into the private R2 bucket as
// one multipart object. Nothing gets in without a valid upload code, and only video and audio is
// accepted: the extension, the declared type and the file's own first bytes are all checked.
//
// Uploads work without a code. Then automatic limits apply so storage can't be filled: a maximum file
// size, a few files per visitor per day, and a daily total for everyone. An upload code (optional,
// made in Spectra) lifts those limits for one customer.
//
//   POST /u/check               { code? }                             -> limits (for the code, or public)
//   POST /u/start               { code, file, language, speakers, notes, contact, consent } -> upload id
//   PUT  /u/part/{id}/{n}       the n-th piece (header X-Upload-Code)  -> { etag }
//   POST /u/complete/{id}       { code, parts: [{ n, etag }] }          -> reference
//   POST /u/abort/{id}          { code }
//   POST /u/ping                { path, ref, event? }  visit/action phone alerts (ntfy)
//   POST /u/contact             { topic, email, name?, reference?, message }  contact form -> email
//
// Bucket layout (all private; Spectra reads and manages it with its R2 key):
//   intake/codes/{CODE}.json          upload code: client, limits, expiry, usage
//   intake/limits/{date}/...          daily upload counters for uploads without a code
//   intake/pending/{id}.json          an upload in progress
//   intake/submissions/{id}.json      a finished upload waiting in Spectra's inbox
//   intake/files/{id}/{name}          the file itself
//   intake/messages/{id}.json         a contact-form message (deleted after 90 days)

export const PART_SIZE = 32 * 1024 * 1024;          // every piece but the last is exactly this size
const MAX_FILE_MB_CAP = 4096;                         // hard ceiling, whatever a code allows
const PENDING_HOURS = 24;                             // unfinished uploads are cleaned up after this

export const MEDIA_TYPES = {
  ".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/quicktime", ".mkv": "video/x-matroska",
  ".webm": "video/webm", ".avi": "video/x-msvideo", ".mpeg": "video/mpeg", ".mpg": "video/mpeg",
  ".3gp": "video/3gpp", ".mp3": "audio/mpeg", ".wav": "audio/wav", ".m4a": "audio/mp4",
  ".ogg": "audio/ogg", ".flac": "audio/flac", ".aac": "audio/aac",
};
const num = (v, d) => (Number.isFinite(Number(v)) && Number(v) > 0 ? Number(v) : d);
const publicLimits = (env) => ({
  max_mb: Math.min(num(env.PUBLIC_MAX_MB, 2048), MAX_FILE_MB_CAP),
  per_visitor: num(env.PUBLIC_FILES_PER_VISITOR, 5),     // files per visitor per day
  daily_files: num(env.PUBLIC_DAILY_FILES, 30),           // files per day, everyone together
  daily_mb: num(env.PUBLIC_DAILY_MB, 4096),               // MB per day, everyone together
});
const today = () => new Date().toISOString().slice(0, 10);

async function visitorKey(request, env) {
  // the visitor's IP address, hashed: only used to count uploads per day, never stored as is
  const ip = request.headers.get("cf-connecting-ip") || "unknown";
  const data = new TextEncoder().encode(`${env.VISITOR_SALT || "spectra-intake"}:${ip}`);
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", data));
  return [...hash.slice(0, 8)].map((x) => x.toString(16).padStart(2, "0")).join("");
}

async function publicRoom(request, env, size = 0) {
  const lim = publicLimits(env), day = today(), who = await visitorKey(request, env);
  const total = (await getJSON(env, `intake/limits/${day}/total.json`)) || { files: 0, bytes: 0 };
  const mine = (await getJSON(env, `intake/limits/${day}/${who}.json`)) || { files: 0 };
  if (mine.files >= lim.per_visitor) return { error: `You can upload up to ${lim.per_visitor} files a day. Please try again tomorrow, or contact us for a larger allowance.` };
  if (total.files >= lim.daily_files || total.bytes + size > lim.daily_mb * 1048576) {
    return { error: "We've reached today's upload limit. Please try again tomorrow." };
  }
  return { lim, day, who, total, mine };
}

const MODES = new Set(["thorough", "fast"]);
const GENRES = new Set(["auto", "commentary", "speech", "interview", "debate", "sermon", "satire", "vlog"]);
const LANGUAGES = new Set(["auto", "ur", "pa", "hi", "en", "sd", "ps", "ar", "fa", "bn"]);

const ID_RE = /^[a-f0-9]{24}$/;
const CODE_RE = /^SPC-[A-HJ-NP-Z2-9]{5}-[A-HJ-NP-Z2-9]{5}$/;

export function normaliseCode(raw) {
  const s = String(raw || "").toUpperCase().replace(/[^A-Z0-9]/g, "");
  const body = s.startsWith("SPC") ? s.slice(3) : s;
  if (body.length !== 10) return null;
  const code = `SPC-${body.slice(0, 5)}-${body.slice(5)}`;
  return CODE_RE.test(code) ? code : null;
}

export function extOf(name) {
  const m = String(name || "").toLowerCase().match(/\.[a-z0-9]{2,5}$/);
  return m ? m[0] : "";
}

export function safeName(name, ext) {
  const base = String(name || "file").replace(/\.[^.]*$/, "").normalize("NFKD")
    .replace(/[^\w\- ]+/g, "").trim().replace(/\s+/g, "-").slice(0, 80) || "file";
  return base + ext;
}

// The first bytes of every real video or audio container. Anything else (a renamed document,
// an executable, an image) fails here even if its name ends in .mp4.
export function looksLikeMedia(b) {
  if (!b || b.length < 12) return false;
  const at = (i, s) => [...s].every((c, j) => b[i + j] === c.charCodeAt(0));
  if (at(4, "ftyp") || at(4, "moov") || at(4, "mdat") || at(4, "wide") || at(4, "free") || at(4, "skip")) return true; // MP4, MOV, M4A, 3GP
  if (b[0] === 0x1a && b[1] === 0x45 && b[2] === 0xdf && b[3] === 0xa3) return true;    // MKV, WebM
  if (at(0, "RIFF") && (at(8, "AVI ") || at(8, "WAVE"))) return true;                   // AVI, WAV
  if (at(0, "ID3")) return true;                                                         // MP3 with tags
  if (b[0] === 0xff && (b[1] & 0xe0) === 0xe0) return true;                              // MP3 / AAC frame
  if (at(0, "OggS") || at(0, "fLaC")) return true;                                       // OGG, FLAC
  if (b[0] === 0 && b[1] === 0 && b[2] === 1 && (b[3] === 0xba || b[3] === 0xb3)) return true; // MPEG
  return false;
}

function newId() {
  const a = new Uint8Array(12);
  crypto.getRandomValues(a);
  return [...a].map((x) => x.toString(16).padStart(2, "0")).join("");
}

function allowedOrigin(request, env) {
  const origin = request.headers.get("origin") || "";
  const list = String(env.PORTAL_ORIGINS || "").split(",").map((s) => s.trim()).filter(Boolean);
  return list.includes(origin) ? origin : null;
}

function cors(origin) {
  return origin ? {
    "Access-Control-Allow-Origin": origin,
    "Access-Control-Allow-Methods": "POST, PUT, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, X-Upload-Code",
    "Access-Control-Max-Age": "86400",
    "Vary": "Origin",
  } : { "Vary": "Origin" };
}

function reply(status, body, origin) {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store",
      "X-Content-Type-Options": "nosniff", "Cross-Origin-Resource-Policy": "cross-origin",
      ...cors(origin),
    },
  });
}

async function getJSON(env, key) {
  const obj = await env.BUCKET.get(key);
  if (!obj) return null;
  try { return await obj.json(); } catch { return null; }
}

async function putJSON(env, key, value) {
  await env.BUCKET.put(key, JSON.stringify(value), { httpMetadata: { contentType: "application/json" } });
}

async function readBody(request) {
  const len = Number(request.headers.get("content-length") || 0);
  if (len > 20000) return null;
  try { return await request.json(); } catch { return null; }
}

// A code is usable when it exists, isn't revoked or expired, and has files left.
async function loadCode(env, raw, now = Date.now() / 1000) {
  const code = normaliseCode(raw);
  if (!code) return { error: "That upload code isn't valid. Check it and try again." };
  const rec = await getJSON(env, `intake/codes/${code}.json`);
  if (!rec || rec.revoked) return { error: "That upload code isn't valid. Check it and try again." };
  if (now >= rec.expires_at) return { error: "That upload code has expired. Ask for a new one." };
  if ((rec.used_files || 0) >= rec.max_files) return { error: "This upload code has no uploads left. Ask for a new one." };
  return { code, rec };
}

const limits = (rec) => ({
  client: rec.client,
  files_left: rec.max_files - (rec.used_files || 0),
  max_mb: Math.min(rec.max_mb || 2048, MAX_FILE_MB_CAP),
  expires_at: rec.expires_at,
});

function clean(s, n) {
  return String(s || "").replace(/[\u0000-\u001f\u007f]/g, " ").trim().slice(0, n);
}

async function start(request, env, origin) {
  const body = await readBody(request);
  if (!body) return reply(400, { error: "Bad request" }, origin);
  let code = null, rec = null, lim;
  if (body.code) {
    const found = await loadCode(env, body.code);
    if (found.error) return reply(403, { error: found.error }, origin);
    ({ code, rec } = found);
    lim = limits(rec);
  } else {
    const room = await publicRoom(request, env, Number(body.file?.size) || 0);
    if (room.error) return reply(429, { error: room.error }, origin);
    lim = { max_mb: room.lim.max_mb };
  }

  const file = body.file || {};
  const ext = extOf(file.name);
  const size = Number(file.size);
  if (!MEDIA_TYPES[ext]) return reply(415, { error: "Only video and audio files can be uploaded." }, origin);
  const declared = String(file.type || "");
  if (declared && !/^(video|audio)\//.test(declared) && declared !== "application/octet-stream") {
    return reply(415, { error: "Only video and audio files can be uploaded." }, origin);
  }
  if (!Number.isFinite(size) || size <= 0) return reply(400, { error: "That file is empty." }, origin);
  if (size > lim.max_mb * 1024 * 1024) return reply(413, { error: `Files can be up to ${lim.max_mb} MB.` }, origin);
  if (body.consent !== true) return reply(400, { error: "Please confirm you have the right to send these files." }, origin);
  const contact = body.contact || {};
  const email = clean(contact.email, 200);
  // Fiverr / Upwork buyers give their order number instead of an email (the platforms keep contact in-house)
  const order = clean(contact.order, 40).replace(/[^\w#\- ]/g, "");
  const emailOk = /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email);
  if (!emailOk && order.length < 3) return reply(400, { error: "Please enter a valid email address, or your order number." }, origin);

  const id = newId();
  const name = safeName(file.name, ext);
  const key = `intake/files/${id}/${name}`;
  const mpu = await env.BUCKET.createMultipartUpload(key, {
    httpMetadata: { contentType: MEDIA_TYPES[ext] },
    customMetadata: { code, id },
  });
  const pending = {
    id, code, client: rec?.client || clean(contact.organisation, 160) || clean(contact.name, 120) || (emailOk ? email : `Order ${order}`), key, upload_id: mpu.uploadId,
    mode: MODES.has(body.mode) ? body.mode : "thorough",
    filename: clean(file.name, 200), size, ext, part_size: PART_SIZE, parts: Math.ceil(size / PART_SIZE),
    language: LANGUAGES.has(body.language) ? body.language : "auto",
    speakers: Math.max(0, Math.min(10, Number(body.speakers) || 0)),
    genre: GENRES.has(body.genre) ? body.genre : "auto",
    notes: clean(body.notes, 2000),
    contact: { name: clean(contact.name, 120), email: emailOk ? email : "", order, organisation: clean(contact.organisation, 160) },
    created_at: Math.floor(Date.now() / 1000),
  };
  await putJSON(env, `intake/pending/${id}.json`, pending);
  return reply(200, { id, part_size: PART_SIZE, parts: pending.parts }, origin);
}

async function loadPending(env, id, rawCode) {
  if (!ID_RE.test(id || "")) return null;
  const p = await getJSON(env, `intake/pending/${id}.json`);
  if (!p || p.code !== normaliseCode(rawCode)) return null;
  return p;
}

async function uploadPart(request, env, origin, id, n) {
  const p = await loadPending(env, id, request.headers.get("x-upload-code"));
  if (!p) return reply(404, { error: "Upload not found. Start again." }, origin);
  const part = Number(n);
  if (!Number.isInteger(part) || part < 1 || part > p.parts) return reply(400, { error: "Bad part number" }, origin);
  const expected = part < p.parts ? p.part_size : p.size - p.part_size * (p.parts - 1);
  const len = Number(request.headers.get("content-length"));
  if (len !== expected || !request.body) return reply(400, { error: "Unexpected piece size" }, origin);
  const mpu = env.BUCKET.resumeMultipartUpload(p.key, p.upload_id);
  const done = await mpu.uploadPart(part, request.body);
  return reply(200, { n: part, etag: done.etag }, origin);
}

async function complete(request, env, origin, id, ctx) {
  const body = await readBody(request);
  const p = body && await loadPending(env, id, body.code);
  if (!p) return reply(404, { error: "Upload not found. Start again." }, origin);
  const parts = (Array.isArray(body.parts) ? body.parts : [])
    .map((x) => ({ partNumber: Number(x.n), etag: String(x.etag || "") }))
    .sort((a, b) => a.partNumber - b.partNumber);
  if (parts.length !== p.parts || parts.some((x, i) => x.partNumber !== i + 1 || !x.etag)) {
    return reply(400, { error: "Some pieces are missing. Try the upload again." }, origin);
  }
  const mpu = env.BUCKET.resumeMultipartUpload(p.key, p.upload_id);
  let obj;
  try {
    obj = await mpu.complete(parts);
  } catch {
    return reply(400, { error: "The upload couldn't be put together. Try again." }, origin);
  }
  const reject = async (status, error) => {
    await env.BUCKET.delete([p.key, `intake/pending/${id}.json`]);
    return reply(status, { error }, origin);
  };
  if (obj.size !== p.size) return reject(400, "The file arrived incomplete. Try again.");
  const head = await env.BUCKET.get(p.key, { range: { offset: 0, length: 64 } });
  const bytes = head ? new Uint8Array(await head.arrayBuffer()) : null;
  if (!looksLikeMedia(bytes)) return reject(415, "This doesn't look like a video or audio file, so it wasn't accepted.");

  let filesLeft = null;
  if (p.code) {
    // count the upload against the code (re-check: the code may have been used up meanwhile)
    const found = await loadCode(env, p.code);
    if (found.error) return reject(403, found.error);
    const rec = found.rec;
    rec.used_files = (rec.used_files || 0) + 1;
    rec.used_bytes = (rec.used_bytes || 0) + p.size;
    await putJSON(env, `intake/codes/${p.code}.json`, rec);
    filesLeft = rec.max_files - rec.used_files;
  } else {
    const room = await publicRoom(request, env, p.size);
    if (room.error) return reject(429, room.error);
    await putJSON(env, `intake/limits/${room.day}/total.json`, { files: room.total.files + 1, bytes: room.total.bytes + p.size });
    await putJSON(env, `intake/limits/${room.day}/${room.who}.json`, { files: room.mine.files + 1 });
    filesLeft = room.lim.per_visitor - room.mine.files - 1;
  }

  const { upload_id, part_size, parts: _n, ...keep } = p;
  const submission = { ...keep, status: "new", uploaded_at: Math.floor(Date.now() / 1000) };
  await putJSON(env, `intake/submissions/${id}.json`, submission);
  await env.BUCKET.delete(`intake/pending/${id}.json`);
  const alert = Promise.all([
    sendEmail(env, uploadEmail(id, submission, env)).catch((err) => console.error("upload email failed", err)),
    notifyNtfy(env, request, "Spectra: new video uploaded", ntfyText(id, submission), "high")
      .catch((err) => console.error("ntfy alert failed", err)),
  ]);
  if (ctx?.waitUntil) ctx.waitUntil(alert); else await alert;   // don't make the customer wait for the alerts
  return reply(200, { reference: id.slice(0, 8).toUpperCase(), filename: p.filename, files_left: filesLeft }, origin);
}

/* New-upload alert, emailed to CONTACT_TO (Telegram is blocked in Pakistan, so alerts go by email).
   Plain text so customer-typed text can't break the message. */
export function alertText(id, s) {
  const c = s.contact || {};
  const mb = (s.size || 0) / 1048576;
  const lines = [
    "New Spectra upload",
    `File: ${s.filename} (${mb >= 1024 ? (mb / 1024).toFixed(2) + " GB" : mb.toFixed(1) + " MB"})`,
    c.order ? `Order: ${c.order}` : c.email ? `Email: ${c.email}` : null,
    c.name ? `Name: ${c.name}` : null,
    `Mode: ${s.mode || "thorough"} · Language: ${s.language || "auto"}${s.speakers ? ` · Speakers: ${s.speakers}` : ""}`,
    s.notes ? `Note: ${String(s.notes).slice(0, 500)}` : null,
    `Reference: ${id.slice(0, 8).toUpperCase()}`,
    "Open the Spectra Inbox to analyse it (kept for 14 days).",
  ];
  return lines.filter(Boolean).join("\n");
}

export function uploadEmail(id, s, env) {
  const c = s.contact || {};
  const mail = {
    sender: { name: "Spectra", email: env.CONTACT_FROM || env.CONTACT_TO },
    to: [{ email: env.CONTACT_TO, name: "Spectra support" }],
    subject: `Spectra: new upload ${String(s.filename || "").slice(0, 80)} [${id.slice(0, 8).toUpperCase()}]`,
    textContent: alertText(id, s),
    tags: ["spectra-upload"],
  };
  if (c.email) mail.replyTo = c.name ? { email: c.email, name: c.name } : { email: c.email };
  return mail;
}

/* Phone alert through ntfy (topic in the NTFY_TOPIC var). ntfy topics are not private, so this text
   never includes the customer's email, name, order number or notes: those stay in the email and the Inbox. */
export function ntfyText(id, s) {
  const mb = (s.size || 0) / 1048576;
  return [
    `${mb >= 1024 ? (mb / 1024).toFixed(2) + " GB" : mb.toFixed(1) + " MB"} · ${s.mode || "thorough"} · ${s.language || "auto"}`,
    s.contact?.order ? "Marketplace order (Fiverr/Upwork)" : "Direct customer",
    `Reference: ${id.slice(0, 8).toUpperCase()} · open the Spectra Inbox`,
  ].join("\n");
}

const BOTS = /bot|crawl|spider|slurp|headless|lighthouse|preview|python|curl|wget/i;

function flagOf(cc) {
  return cc && cc.length === 2 ? String.fromCodePoint(...[...cc.toUpperCase()].map((c) => 0x1f1e6 + c.charCodeAt(0) - 65)) : "🌍";
}

async function notifyNtfy(env, request, title, message, priority = "default") {
  if (!env.NTFY_TOPIC) return false;
  const cf = request.cf || {};
  const where = [cf.city, cf.country].filter(Boolean).join(", ") || "Unknown location";
  const r = await fetch("https://ntfy.sh/", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ topic: env.NTFY_TOPIC, title: `${flagOf(cf.country)} ${title}`, message: `${message}\n${where}`,
                           tags: ["movie_camera"], priority: priority === "high" ? 4 : 3 }),
  });
  return r.ok;
}

// POST /u/ping { path, ref, event? }: visit and action alerts from the upload website.
const PING_EVENTS = { visit: "Spectra site visitor", demo: "Spectra: opened the sample report", start: "Spectra: started an upload" };
async function ping(request, env, origin, ctx) {
  const ua = request.headers.get("user-agent") || "";
  const body = (await readBody(request)) || {};
  const title = PING_EVENTS[body.event] || PING_EVENTS.visit;
  if (ua && !BOTS.test(ua)) {
    let from = "direct";
    try { if (body.ref) from = new URL(String(body.ref)).hostname.replace(/^www\./, ""); } catch {}
    const device = /iphone|ipad/i.test(ua) ? "iPhone" : /android/i.test(ua) ? "Android" : /windows/i.test(ua) ? "Windows"
      : /mac os/i.test(ua) ? "Mac" : /linux/i.test(ua) ? "Linux" : "Unknown device";
    const msg = `${String(body.path || "/").slice(0, 120)}\nFrom: ${from} · ${device}`;
    const p = notifyNtfy(env, request, title, msg).catch(() => {});
    if (ctx?.waitUntil) ctx.waitUntil(p); else await p;
  }
  return new Response(null, { status: 204, headers: cors(origin) });
}

// POST /u/contact { topic, email, name?, reference?, message, website }: the website's contact form.
// Stored privately in the bucket (deleted after 90 days), emailed to CONTACT_TO and sent by Telegram; the ntfy alert
// carries only the topic, never the sender's details.
export const CONTACT_TOPICS = {
  question: "Question", quote: "Order or quote", refund: "Refund", delete: "Delete my data",
  privacy: "Privacy question", misuse: "Report misuse", other: "Other",
};
const MESSAGES_PER_VISITOR = 5;    // per day
const MESSAGES_PER_DAY = 100;      // everyone together

export function contactText(id, m) {
  return [
    `New Spectra message: ${CONTACT_TOPICS[m.topic] || "Other"}`,
    `From: ${m.name ? `${m.name} <${m.email}>` : m.email}`,
    m.reference ? `Reference: ${m.reference}` : null,
    "",
    m.message,
    "",
    `Message ${id.slice(0, 8).toUpperCase()} · reply by email`,
  ].filter((x) => x !== null).join("\n");
}

/* Emails a contact-form message to CONTACT_TO (support@doc-notary.com, forwarded by ImprovMX) through
   Brevo. Needs the Worker secret BREVO_API_KEY; without it nothing is sent, the message waits in the
   bucket, and the hourly job keeps retrying until the email goes out. CONTACT_FROM must be a sender or domain verified in Brevo. Reply-To is
   the person who wrote, so answering is just "Reply". */
export function contactEmail(id, m, env) {
  return {
    sender: { name: "Spectra", email: env.CONTACT_FROM || env.CONTACT_TO },
    to: [{ email: env.CONTACT_TO, name: "Spectra support" }],
    replyTo: m.name ? { email: m.email, name: m.name } : { email: m.email },
    subject: `Spectra: ${CONTACT_TOPICS[m.topic] || "Other"} from ${m.name || m.email} [${id.slice(0, 8).toUpperCase()}]`,
    textContent: contactText(id, m).replace("reply by email", "reply to this email to answer"),
    tags: ["spectra-contact"],
  };
}

export async function sendEmail(env, mail) {
  if (!env.BREVO_API_KEY || !env.CONTACT_TO) { console.error("email not sent: BREVO_API_KEY or CONTACT_TO missing"); return false; }
  const r = await fetch("https://api.brevo.com/v3/smtp/email", {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json", "api-key": env.BREVO_API_KEY },
    body: JSON.stringify(mail),
  });
  if (!r.ok) console.error("email", r.status, (await r.text()).slice(0, 300));
  return r.ok;
}

// Emails a stored message and records the result, so the hourly job can retry the ones that failed.
async function emailMessage(env, id, msg) {
  const ok = await sendEmail(env, contactEmail(id, msg, env));
  if (ok) await putJSON(env, `intake/messages/${id}.json`, { ...msg, emailed: true });
  return ok;
}

// Hourly: email any message from the last 14 days that hasn't been emailed yet.
export async function retryMessageEmails(env, now = Date.now() / 1000) {
  if (!env.BREVO_API_KEY || !env.CONTACT_TO) return 0;
  let sent = 0, cursor;
  do {
    const list = await env.BUCKET.list({ prefix: "intake/messages/", cursor });
    for (const o of list.objects) {
      const msg = await getJSON(env, o.key);
      if (!msg || msg.emailed || now - (msg.created_at || 0) > 14 * 86400) continue;
      if (await emailMessage(env, msg.id, msg)) sent++;
    }
    cursor = list.truncated ? list.cursor : undefined;
  } while (cursor);
  return sent;
}

async function contact(request, env, origin, ctx) {
  const body = await readBody(request);
  if (!body) return reply(400, { error: "Bad request" }, origin);
  const id = newId(), reference = id.slice(0, 8).toUpperCase();
  if (body.website) return reply(200, { reference }, origin);   // honeypot filled in: a bot, quietly ignored
  const email = clean(body.email, 200);
  const message = String(body.message || "").replace(/[\u0000-\u0008\u000b-\u001f\u007f]/g, " ").trim().slice(0, 4000);
  if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) return reply(400, { error: "Please enter a valid email address so we can reply." }, origin);
  if (message.length < 5) return reply(400, { error: "Please write a short message." }, origin);

  const day = today(), who = await visitorKey(request, env);
  const mineKey = `intake/limits/${day}/msg-${who}.json`, allKey = `intake/limits/${day}/msg-total.json`;
  const mine = (await getJSON(env, mineKey)) || { files: 0 }, all = (await getJSON(env, allKey)) || { files: 0 };
  if (mine.files >= MESSAGES_PER_VISITOR || all.files >= MESSAGES_PER_DAY) {
    return reply(429, { error: "Too many messages today. Please try again tomorrow." }, origin);
  }
  await putJSON(env, mineKey, { files: mine.files + 1 });
  await putJSON(env, allKey, { files: all.files + 1 });

  const msg = {
    id, topic: CONTACT_TOPICS[body.topic] ? body.topic : "other", email, name: clean(body.name, 120),
    reference: clean(body.reference, 60), message, created_at: Math.floor(Date.now() / 1000),
  };
  await putJSON(env, `intake/messages/${id}.json`, msg);
  const alert = Promise.all([
    emailMessage(env, id, msg).catch((err) => console.error("contact email failed", err)),
    notifyNtfy(env, request, `Spectra message: ${CONTACT_TOPICS[msg.topic]}`, `Message ${reference} · see your email`, "high")
      .catch((err) => console.error("ntfy contact alert failed", err)),
  ]);
  if (ctx?.waitUntil) ctx.waitUntil(alert); else await alert;
  return reply(200, { reference }, origin);
}

async function abort(request, env, origin, id) {
  const body = await readBody(request);
  const p = body && await loadPending(env, id, body.code);
  if (!p) return reply(200, { aborted: false }, origin);
  try { await env.BUCKET.resumeMultipartUpload(p.key, p.upload_id).abort(); } catch {}
  await env.BUCKET.delete(`intake/pending/${id}.json`);
  return reply(200, { aborted: true }, origin);
}

export async function handleIntake(request, env, url, ctx) {
  const origin = allowedOrigin(request, env);
  if (!origin) return reply(403, { error: "Uploads are only accepted from the upload website." }, null);
  if (request.method === "OPTIONS") return new Response(null, { status: 204, headers: cors(origin) });

  const path = url.pathname;
  if (request.method === "POST" && path === "/u/check") {
    const body = await readBody(request);
    if (!body?.code) {
      const room = await publicRoom(request, env);
      const lim = publicLimits(env);
      return reply(200, { code: null, client: null, max_mb: lim.max_mb, files_left: room.error ? 0 : lim.per_visitor - room.mine.files,
                          note: room.error || null, part_size: PART_SIZE, types: Object.keys(MEDIA_TYPES) }, origin);
    }
    const found = await loadCode(env, body?.code);
    if (found.error) return reply(403, { error: found.error }, origin);
    return reply(200, { code: found.code, ...limits(found.rec), part_size: PART_SIZE, types: Object.keys(MEDIA_TYPES) }, origin);
  }
  if (request.method === "POST" && path === "/u/ping") return ping(request, env, origin, ctx);
  if (request.method === "POST" && path === "/u/contact") return contact(request, env, origin, ctx);
  if (request.method === "POST" && path === "/u/start") return start(request, env, origin);
  let m = path.match(/^\/u\/part\/([a-f0-9]{24})\/(\d{1,4})$/);
  if (request.method === "PUT" && m) return uploadPart(request, env, origin, m[1], m[2]);
  m = path.match(/^\/u\/complete\/([a-f0-9]{24})$/);
  if (request.method === "POST" && m) return complete(request, env, origin, m[1], ctx);
  m = path.match(/^\/u\/abort\/([a-f0-9]{24})$/);
  if (request.method === "POST" && m) return abort(request, env, origin, m[1]);
  return reply(404, { error: "Not found" }, origin);
}

// Hourly: drop unfinished uploads, and customer files older than the retention period.
export async function cleanupIntake(env, now = Date.now() / 1000) {
  const days = Number(env.INTAKE_RETENTION_DAYS || 14);
  let removed = 0;
  for (const [prefix, maxAge, finish] of [
    ["intake/limits/", 3 * 86400, async (_rec, key) => { await env.BUCKET.delete(key); }],
    ["intake/pending/", PENDING_HOURS * 3600, async (rec, key) => {
      try { await env.BUCKET.resumeMultipartUpload(rec.key, rec.upload_id).abort(); } catch {}
      await env.BUCKET.delete(key);
    }],
    ["intake/submissions/", days * 86400, async (rec, key) => {
      await env.BUCKET.delete([rec.key, key]);
    }],
    ["intake/messages/", 90 * 86400, async (_rec, key) => { await env.BUCKET.delete(key); }],
  ]) {
    let cursor;
    do {
      const list = await env.BUCKET.list({ prefix, cursor });
      for (const o of list.objects) {
        const rec = await getJSON(env, o.key);
        const day = o.key.match(/^intake\/limits\/(\d{4}-\d{2}-\d{2})\//);
        const t = day ? Date.parse(day[1]) / 1000 : rec?.uploaded_at || rec?.created_at || 0;
        if (rec && t && now - t >= maxAge) { await finish(rec, o.key); removed++; }
      }
      cursor = list.truncated ? list.cursor : undefined;
    } while (cursor);
  }
  return removed;
}
