// Deploy-time protection for the customer viewer (run by the deploy workflow after build.py).
//
// - report.js + viewer.js become one script wrapped in a closure, then obfuscated, so the page's
//   code can't simply be copied and reused. The readable sources stay in this private repo.
// - CSS and HTML are minified and comments removed.
//
//   npm i --no-save javascript-obfuscator@4.1.1 && node cloudflare/protect.mjs
import { readFileSync, writeFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { fileURLToPath } from "node:url";
import JavaScriptObfuscator from "javascript-obfuscator";

const out = fileURLToPath(new URL("./src/assets.js", import.meta.url));
const { ASSETS } = await import(`./src/assets.js?${Date.now()}`);
if (!ASSETS["report.js"] || !ASSETS["viewer.js"]) throw new Error("assets.js is already protected or incomplete: run build.py first");

const bundle = `(() => {\n"use strict";\n${ASSETS["report.js"]}\n${ASSETS["viewer.js"]}\n})();`;
const app = JavaScriptObfuscator.obfuscate(bundle, {
  compact: true,
  seed: 20261102,
  identifierNamesGenerator: "hexadecimal",
  renameGlobals: false,
  stringArray: true,
  stringArrayEncoding: ["base64"],
  stringArrayThreshold: 0.75,
  stringArrayRotate: true,
  stringArrayShuffle: true,
  splitStrings: true,
  splitStringsChunkLength: 8,
  controlFlowFlattening: true,
  controlFlowFlatteningThreshold: 0.4,
  deadCodeInjection: false,
  selfDefending: true,
  numbersToExpressions: true,
  transformObjectKeys: true,
  unicodeEscapeSequence: false,
}).getObfuscatedCode();

const minCss = (css) => css.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\s+/g, " ").replace(/\s*([{}:;,>])\s*/g, "$1").replace(/;}/g, "}").trim();
const minHtml = (html) => html.replace(/<!--[\s\S]*?-->/g, "").replace(/>\s+</g, "><").replace(/\n\s*/g, " ").trim();

// Browsers cache /assets/* for 10 minutes; a content hash in the URL makes every deploy load at once.
const hash = (t) => createHash("sha256").update(t).digest("hex").slice(0, 10);
const css = minCss(ASSETS["style.css"]);
const viewer = minHtml(ASSETS["viewer.html"].replace(
  /<script src="\/assets\/report\.js" defer><\/script>\s*<script src="\/assets\/viewer\.js" defer><\/script>/,
  `<script src="/assets/app.js?v=${hash(app)}" defer></script>`)
  .replace('href="/assets/style.css"', `href="/assets/style.css?v=${hash(css)}"`));
if (!viewer.includes("/assets/app.js")) throw new Error("viewer.html script tags not found");

const assets = {
  "viewer.html": viewer,
  "notice.html": minHtml(ASSETS["notice.html"]),
  "app.js": app,
  "style.css": css,
};
const body = Object.entries(assets).map(([k, v]) => `  ${JSON.stringify(k)}: ${JSON.stringify(v)}`).join(",\n");
writeFileSync(out, `// Generated and protected at deploy time.\nexport const ASSETS = {\n${body},\n};\n`);
console.log(`protected assets: app.js ${(app.length / 1024).toFixed(0)} KB, viewer.html, style.css`);
