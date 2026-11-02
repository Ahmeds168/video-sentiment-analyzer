# Spectra secure upload

The customer upload website: one static page in Spectra's design, hosted on Vercel.
Customers enter the upload code you created in Spectra (*Customer uploads → Upload codes*),
then send video or audio. Files go to the `spectra-view` Cloudflare Worker
(`cloudflare/src/intake.js`), which checks the code, the file type and the file's first bytes,
and stores it in the private R2 bucket. This site holds no keys.

- `style.css` is a copy of `app/static/style.css` (a test keeps them identical).
- The Worker only accepts uploads from the origins in `PORTAL_ORIGINS` (`cloudflare/wrangler.toml`).
