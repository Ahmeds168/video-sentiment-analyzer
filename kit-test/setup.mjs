#!/usr/bin/env node
// Capacitor Android Starter Kit: one-time setup.
// Asks for your app's details (or takes them as flags), writes the config,
// installs Capacitor, creates the Android project and generates the icons.
//
//   node setup.mjs
//   node setup.mjs --name "My App" --id com.mycompany.myapp --url https://example.com \
//                  --domains "accounts.example.com,*.supabase.co" --color "#0f172a"
//   node setup.mjs --icons-only        (regenerate icons after changing assets/logo.png)

import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { execSync } from 'node:child_process';
import { createInterface } from 'node:readline/promises';
import { stdin, stdout, argv, exit } from 'node:process';

const args = {};
for (let i = 2; i < argv.length; i++) {
  const a = argv[i];
  if (!a.startsWith('--')) continue;
  const key = a.slice(2);
  const next = argv[i + 1];
  if (next === undefined || next.startsWith('--')) args[key] = true;
  else { args[key] = next; i++; }
}

const run = (cmd) => { console.log(`\n$ ${cmd}`); execSync(cmd, { stdio: 'inherit' }); };
const fail = (msg) => { console.error(`\n✗ ${msg}`); exit(1); };

const [major] = process.versions.node.split('.').map(Number);
if (major < 22) fail(`Node.js 22 or newer is needed (you have ${process.versions.node}). Install it from nodejs.org.`);

const CONFIG = 'capacitor.config.json';
const saved = existsSync(CONFIG) ? JSON.parse(readFileSync(CONFIG, 'utf8')) : null;

function icons(color) {
  if (!existsSync('assets/logo.png')) fail('assets/logo.png is missing. Add your logo (a square PNG, 1024×1024 is best).');
  run(`npx capacitor-assets generate --android --iconBackgroundColor "${color}" --iconBackgroundColorDark "${color}" --splashBackgroundColor "${color}" --splashBackgroundColorDark "${color}"`);
}

if (args['icons-only']) {
  if (!saved) fail('Run "node setup.mjs" first.');
  icons(saved.android?.backgroundColor || '#ffffff');
  run('npx cap sync android');
  console.log('\n✓ Icons updated.');
  exit(0);
}

const rl = createInterface({ input: stdin, output: stdout });
async function ask(key, question, fallback, check) {
  let value = args[key];
  while (true) {
    if (value === undefined || value === true) {
      const hint = fallback ? ` [${fallback}]` : '';
      value = (await rl.question(`${question}${hint}: `)).trim() || fallback || '';
    }
    const problem = check ? check(value) : null;
    if (!problem) return value;
    console.log(`  ${problem}`);
    if (args[key] !== undefined) fail(problem);
    value = undefined;
  }
}

console.log('\nCapacitor Android Starter Kit: setup\n');

const url = (await ask('url', 'Your website address (https://...)', saved?.server?.url, (v) => {
  try { const u = new URL(v); return u.protocol === 'https:' ? null : 'Use the https:// address of your site.'; }
  catch { return 'That is not a full web address. Example: https://example.com'; }
})).replace(/\/+$/, '');
const host = new URL(url).hostname;

const name = await ask('name', 'App name (shown under the icon)', saved?.appName || host.replace(/^www\./, '').split('.')[0], (v) => v ? null : 'Enter a name.');

const suggestedId = 'com.' + host.replace(/^www\./, '').split('.').reverse().join('.').replace(/[^a-z0-9.]/gi, '').toLowerCase().replace(/^com\.com\./, 'com.');
const id = await ask('id', 'App ID (permanent, like com.yourcompany.yourapp)', saved?.appId || suggestedId, (v) =>
  /^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*){1,}$/.test(v) ? null : 'Use lowercase letters, numbers and dots, like com.yourcompany.yourapp (each part must start with a letter).');

const extra = await ask('domains', 'Other domains that must open INSIDE the app, comma-separated (login, payments). Leave empty if none', (saved?.server?.allowNavigation || []).filter((d) => d !== host && d !== `*.${host.replace(/^www\./, '')}`).join(','));

const color = await ask('color', 'Background colour (hex, shown while pages load)', saved?.android?.backgroundColor || '#ffffff', (v) =>
  /^#[0-9a-fA-F]{6}$/.test(v) ? null : 'Use a 6-digit hex colour like #0f172a.');
rl.close();

const bare = host.replace(/^www\./, '');
const allow = [...new Set([host, bare, `*.${bare}`, ...String(extra).split(',').map((d) => d.trim()).filter(Boolean)])];

const config = {
  appId: id,
  appName: name,
  webDir: 'www',
  server: { url, allowNavigation: allow, androidScheme: 'https', errorPath: 'index.html' },
  android: { backgroundColor: color },
};
writeFileSync(CONFIG, JSON.stringify(config, null, 2) + '\n');
console.log(`\n✓ Wrote ${CONFIG}`);

const offline = readFileSync('www/index.html', 'utf8')
  .replace(/<title>.*?<\/title>/, `<title>${name}</title>`)
  .replace(/(<h1[^>]*>).*?(<\/h1>)/, `$1${name}$2`)
  .replace(/--bg:\s*#[0-9a-fA-F]{6}/, `--bg: ${color}`)
  .replace(/data-url="[^"]*"/, `data-url="${url}"`);
writeFileSync('www/index.html', offline);
console.log('✓ Updated the offline page');

if (!existsSync('node_modules/@capacitor/cli')) run('npm install');
if (!existsSync('android')) run('npx cap add android');
icons(color);
run('npx cap sync android');

console.log(`
✓ Done. Your Android project is in the "android" folder.

Next:
  • Build on GitHub (no Android Studio): push this folder to GitHub, then open
    Actions → "Build Android APK". See README.md, step 4.
  • Or build on your computer: npm run open  (opens Android Studio)
`);
