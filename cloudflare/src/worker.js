// spectra-view: the customer-facing, read-only report viewer.
//
// Serves  /r/{token}  from a private R2 bucket until the share expires. Customers only ever
// reach this Worker; the Spectra app (and its upload page, history and API) stays private.
//
//   /r/{token}          viewer page
//   /r/{token}/info     title, expiry and options (no internal fields)
//   /r/{token}/accept   POST: the customer agrees to the confidentiality terms (logged, sets a cookie)
//   /r/{token}/report   the customer copy of the report
//   /r/{token}/video    the video, with byte-range support so it can be seeked
//   /assets/*           viewer script and styles
//
// A cron trigger deletes expired shares and their files from the bucket.
import { ASSETS } from "./assets.js";
import { handleIntake, cleanupIntake, retryMessageEmails } from "./intake.js";

const TOKEN_RE = /^[A-Za-z0-9_-]{32}$/;
const SECURITY = {
  "X-Robots-Tag": "noindex, nofollow, noarchive",
  "Referrer-Policy": "no-referrer",
  "X-Content-Type-Options": "nosniff",
  "X-Frame-Options": "DENY",
  "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
  "Cross-Origin-Resource-Policy": "same-origin",   // other sites can't embed the video or data
  "Cross-Origin-Opener-Policy": "same-origin",
};
const CSP = [
  "default-src 'none'",
  "script-src 'self' https://cdnjs.cloudflare.com",
  "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com",
  "font-src https://fonts.gstatic.com",
  "img-src 'self' data:",
  "media-src 'self'",
  "connect-src 'self'",
  "base-uri 'none'",
  "form-action 'none'",
  "frame-ancestors 'none'",
].join("; ");

const TYPES = { ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8" };

function headers(extra = {}) {
  return new Headers({ ...SECURITY, ...extra });
}

function page(status, title, message) {
  const html = ASSETS["notice.html"].replaceAll("{{TITLE}}", title).replaceAll("{{MESSAGE}}", message);
  return new Response(html, {
    status,
    headers: headers({ "Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store", "Content-Security-Policy": CSP }),
  });
}

function json(status, body) {
  return new Response(JSON.stringify(body), {
    status,
    headers: headers({ "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store" }),
  });
}

async function loadShare(env, token) {
  const obj = await env.BUCKET.get(`shares/${token}.json`);
  if (!obj) return null;
  try {
    return await obj.json();
  } catch {
    return null;
  }
}

const cookieName = (token) => `sv_${token}`;

function hasAccepted(request, token) {
  const cookies = request.headers.get("cookie") || "";
  return cookies.split(/;\s*/).some((c) => c === `${cookieName(token)}=1`);
}

async function loadViews(env, token) {
  const obj = await env.BUCKET.get(`views/${token}.json`);
  if (!obj) return { accepted_at: null, views: 0, last_viewed_at: null };
  try { return await obj.json(); } catch { return { accepted_at: null, views: 0, last_viewed_at: null }; }
}

async function saveViews(env, token, views) {
  await env.BUCKET.put(`views/${token}.json`, JSON.stringify(views), { httpMetadata: { contentType: "application/json" } });
}

async function accept(env, token, share) {
  const now = Math.floor(Date.now() / 1000);
  const views = await loadViews(env, token);
  views.accepted_at ||= now;
  views.last_accepted_at = now;
  await saveViews(env, token, views);
  const maxAge = Math.max(60, Math.floor(share.expires_at - now));
  return new Response(null, {
    status: 204,
    headers: headers({
      "Cache-Control": "no-store",
      "Set-Cookie": `${cookieName(token)}=1; Path=/r/${token}; Max-Age=${maxAge}; HttpOnly; Secure; SameSite=Strict`,
    }),
  });
}

async function serveVideo(request, env, token) {
  const key = `videos/${token}.mp4`;
  let obj;
  try {
    obj = await env.BUCKET.get(key, request.headers.has("range") ? { range: request.headers } : {});
  } catch {
    const head = await env.BUCKET.head(key);
    return new Response(null, { status: 416, headers: headers(head ? { "Content-Range": `bytes */${head.size}` } : {}) });
  }
  if (!obj) return json(404, { error: "No video for this report" });

  const h = headers({ "Accept-Ranges": "bytes", "Cache-Control": "private, no-store", "ETag": obj.httpEtag });
  obj.writeHttpMetadata(h);
  if (!h.has("Content-Type")) h.set("Content-Type", "video/mp4");
  let status = 200, length = obj.size;
  if (request.headers.has("range") && obj.range) {
    let offset, len;
    if ("suffix" in obj.range) {
      len = Math.min(obj.range.suffix, obj.size);
      offset = obj.size - len;
    } else {
      offset = obj.range.offset ?? 0;
      len = obj.range.length ?? obj.size - offset;
    }
    status = 206;
    length = len;
    h.set("Content-Range", `bytes ${offset}-${offset + len - 1}/${obj.size}`);
  }
  h.set("Content-Length", String(length));
  return new Response(request.method === "HEAD" ? null : obj.body, { status, headers: h });
}

async function handle(request, env, ctx) {
  const url = new URL(request.url);
  if (url.pathname.startsWith("/u/")) return handleIntake(request, env, url, ctx);   // customer uploads (intake.js)
  const isAccept = request.method === "POST" && /^\/r\/[^/]+\/accept\/?$/.test(url.pathname);
  if (request.method !== "GET" && request.method !== "HEAD" && !isAccept) return json(405, { error: "Method not allowed" });

  if (url.pathname.startsWith("/assets/")) {
    const name = url.pathname.slice("/assets/".length);
    const ext = name.slice(name.lastIndexOf("."));
    if (!(name in ASSETS) || !(ext in TYPES)) return json(404, { error: "Not found" });
    return new Response(ASSETS[name], { headers: headers({ "Content-Type": TYPES[ext], "Cache-Control": "public, max-age=600" }) });
  }

  const m = url.pathname.match(/^\/r\/([^/]+)(?:\/(info|report|video|accept))?\/?$/);
  if (!m) {
    if (url.pathname === "/favicon.ico") return new Response(null, { status: 204 });
    return page(404, "Nothing here", "Spectra reports open from the link you were sent.");
  }
  const [, token, part] = m;
  const valid = TOKEN_RE.test(token);
  const share = valid ? await loadShare(env, token) : null;
  if (!share) {
    return part ? json(404, { error: "This link isn't valid" })
      : page(404, "This link isn't valid", "Check that you opened the whole link, or ask the person who sent it for a new one.");
  }
  if (Date.now() / 1000 >= share.expires_at) {
    return part ? json(410, { error: "This link has expired" })
      : page(410, "This link has expired", "Ask the person who sent it for a new link.");
  }

  // The report data and the video are only for the viewer page itself. Modern browsers mark every
  // request with Sec-Fetch-Site; opening /report or /video directly (or from another site) is refused.
  // Browsers too old to send the header are still served, so nobody is locked out.
  const site = request.headers.get("sec-fetch-site");
  if (part && site && site !== "same-origin") {
    return json(403, { error: "Open the report from its link" });
  }

  if (!part) {
    return new Response(ASSETS["viewer.html"], {
      headers: headers({ "Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store", "Content-Security-Policy": CSP }),
    });
  }
  if (part === "info") {
    return json(200, {
      title: share.title || "Analysis report",
      created_at: share.created_at,
      expires_at: share.expires_at,
      has_video: !!share.has_video,
      allow_download: !!share.allow_download,
      recipient: share.recipient || null,
      ref: token.slice(0, 6),
      accepted: hasAccepted(request, token),
    });
  }
  if (part === "accept") {
    if (!isAccept) return json(405, { error: "Method not allowed" });
    return accept(env, token, share);
  }
  // nothing is served until the customer has agreed to the confidentiality terms
  if (!hasAccepted(request, token)) return json(403, { error: "Agree to the terms first" });
  if (part === "report") {
    const obj = await env.BUCKET.get(`reports/${token}.json`);
    if (!obj) return json(404, { error: "Report not found" });
    const views = await loadViews(env, token);
    views.views = (views.views || 0) + 1;
    views.last_viewed_at = Math.floor(Date.now() / 1000);
    await saveViews(env, token, views);
    return new Response(obj.body, { headers: headers({ "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store" }) });
  }
  if (!share.has_video) return json(404, { error: "No video for this report" });
  return serveVideo(request, env, token);
}

export async function cleanup(env, now = Date.now() / 1000) {
  let cursor, removed = 0;
  do {
    const list = await env.BUCKET.list({ prefix: "shares/", cursor, include: ["customMetadata"] });
    for (const obj of list.objects) {
      const token = obj.key.slice("shares/".length, -".json".length);
      let expires = Number(obj.customMetadata?.expires_at);
      if (!expires) expires = (await loadShare(env, token))?.expires_at ?? 0;
      if (expires && now >= expires) {
        await env.BUCKET.delete([`shares/${token}.json`, `reports/${token}.json`, `videos/${token}.mp4`, `views/${token}.json`]);
        removed++;
      }
    }
    cursor = list.truncated ? list.cursor : undefined;
  } while (cursor);
  return removed;
}

export default {
  async fetch(request, env, ctx) {
    try {
      return await handle(request, env, ctx);
    } catch (err) {
      console.error(err);
      return page(500, "Something went wrong", "Please try again in a minute.");
    }
  },
  async scheduled(event, env, ctx) {
    ctx.waitUntil(cleanup(env).then((n) => console.log(`removed ${n} expired share(s)`)));
    ctx.waitUntil(cleanupIntake(env).then((n) => console.log(`removed ${n} old upload(s)`)));
    ctx.waitUntil(retryMessageEmails(env).then((n) => n && console.log(`emailed ${n} waiting message(s)`)));
  },
};
