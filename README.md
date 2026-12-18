# Spectra — Detailed Sentiment Analysis for Spoken Video

Upload a video of someone speaking. Spectra transcribes the speech, then reads
**the words, the voice and the face** with ten machine-learning models,
**separates the speakers**, and scores **53 speech categories and 8 visual ones** for every sentence — from misogyny, antisemitism and
Islamophobia to sarcasm, propaganda, threats and empathy — plus 28 emotions,
vocal delivery and facial expression. Every flag links to the exact moment in
the video that triggered it.

## How it works

```
video ──ffmpeg──► 16 kHz audio ──Whisper──► timed transcript, word timings (+ English translation)
  │                    │                          │
  │                    ├─► speaker separation (ECAPA embeddings + clustering, or pyannote)
  │                    │     └─► transcript split at every speaker change
  │                    │                          │
  │                    │                          ├─► sentiment (3)       RoBERTa
  │                    │                          ├─► emotions (28)       RoBERTa / GoEmotions
  │                    │                          ├─► toxicity (7)        Detoxify
  │                    │                          ├─► hate speech         RoBERTa / Dynabench
  │                    │                          ├─► irony / sarcasm     RoBERTa
  │                    │                          └─► 40+ categories      DeBERTa-v3 zero-shot NLI
  │                    ├─► voice emotion (4)  wav2vec2
  │                    └─► prosody: pitch, pitch variability, loudness, pauses, speech rate, raised voice
  └─► frames ─► face detection (OpenCV) ─► facial expression (7)  ViT
                                   │
                    fusion: corroboration · target detection · counter-speech
                            · multimodal emotion · words-vs-delivery mismatch
                                   │
                           report (JSON + dashboard)
```

| Stage | Model | Output |
|---|---|---|
| Speech-to-text | `faster-whisper` (`small` by default) | Timed transcript, language detection, translation to English |
| Sentiment | `cardiffnlp/twitter-roberta-base-sentiment-latest` | negative / neutral / positive |
| Emotions | `SamLowe/roberta-base-go_emotions` | 28 emotions (anger, disgust, grief, pride, remorse…) |
| Toxicity | `detoxify` (unbiased) | toxicity, severe toxicity, obscene, identity attack, insult, threat, sexual explicit |
| Hate speech | `facebook/roberta-hate-speech-dynabench-r4-target` | hate probability |
| Sarcasm | `cardiffnlp/twitter-roberta-base-irony` | irony probability |
| Fine categories | `MoritzLaurer/deberta-v3-base-zeroshot-v2.0` | each hypothesis in `config/categories.yaml` |
| Voice emotion | `superb/wav2vec2-base-superb-er` | angry / happy / sad / neutral |
| Face | OpenCV Haar cascade + `trpakov/vit-face-expression` | 7 facial expressions |
| Speakers | `speechbrain/spkrec-ecapa-voxceleb` + agglomerative clustering (or `pyannote/speaker-diarization-3.1`) | who spoke when |

## Visually disturbing content

Every second a frame is checked by CLIP (`openai/clip-vit-base-patch32`, MIT)
against descriptions of **violence/fighting, blood/gore, weapons, dead bodies,
nudity/sexual imagery, self-harm imagery, explosions/destruction and
accidents**, plus neutral scenes (people talking, studios, streets, kitchen
knives, red paint…) that soak up probability so ordinary frames stay low.
A category must hold on **two neighbouring frames** — single-frame spikes are
usually look-alikes (a microphone or phone read as a gun) and are ignored.
Flagged moments become time ranges you can jump to, appear in a **Visual
content** section, count in the risk score, and show only **heavily blurred
thumbnails** — clear frames are never stored in the report. Silent videos with
no audio track are checked visually too. Prompts, thresholds and the sampling
rate live in `config/visual_content.yaml`; very long videos are sampled less
often (at most 900 frames).

### Second opinion from an image-safety model

CLIP is quick but judges only by looks (a close-up of an arm with a pale drink once matched "self-harm
cuts"). When CLIP flags a frame for **nudity, violence, gore, dead bodies or self-harm**, Google's
**ShieldGemma 2** (`google/shieldgemma-2-4b-it`, Gemma licence: commercial use allowed) is asked whether
the frame breaks the matching policy, and the frame keeps the lower of the two scores, so both must
agree. It uses Google's built-in `sexual` and `violence` policies and our own `self_harm` policy
(`config/visual_content.yaml`). It loads in 4-bit only when something was flagged, checks at most
`VSA_SAFETY_MAX_FRAMES` frames (120), and is released before the second check of passages.

ShieldGemma is gated: accept Google's terms once at huggingface.co/google/shieldgemma-2-4b-it, then add
a Hugging Face read token as the `HF_TOKEN` secret (Colab or Kaggle). Without it, frames are judged by
CLIP alone and the report notes why. Turn it off with `VSA_SAFETY_MODEL=off`. Speaker separation with
pyannote now needs `VSA_HF_TOKEN` specifically, so adding `HF_TOKEN` doesn't change it.

## Abuse in Urdu, Roman Urdu, Punjabi and Hindi

Whisper's English translation often softens or drops gaalis, so an editable
word list (`config/abuse_lexicon.yaml`, ~60 patterns in Roman Urdu, Urdu script
and Devanagari) is matched on the **original-language transcript**. It handles
spelling variants, Urdu letter forms and diacritics, avoids look-alike
innocent words (*gandi*, *gashti party*, *bawa*, *dil*…), keeps ambiguous words
such as *kutta* below the flag threshold, and **masks** terms in reports
(`h****i`). It feeds the *Abusive language (Urdu / Punjabi / Hindi)* category.

## Second check and accuracy tracking

The first-stage models judge each sentence by topic, so they confuse describing a view with holding
it, and analysing a political deal with manipulating the listener. With a GPU, every flagged passage
(at most `VSA_VERIFY_MAX`, default 40 per video) gets a second check by a language model:
[Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) (Apache-2.0), loaded from
Unsloth's ready-made 4-bit copy so it fits a Colab T4. It reads the passage with the transcript around
it, in English and the original language, and answers per flag: keep or reject, with a short reason,
and whether the speaker is giving their own view or reporting someone else's.

- A rejected flag keeps a quarter of its score, so it normally drops below the flag level. The report
  lists it under "cleared by the second check" with the reason, and you can overrule it.
- Turn it off with the **SECOND_CHECK** box in Colab, or `VSA_ENABLE_VERIFY=0`.
- Choose the model with **SECOND_CHECK_MODEL** in Colab, or `VSA_VERIFY_MODEL`: `qwen2.5-7b` (default),
  `qwen3.5-9b` (Qwen3.5-9B, newer) or `gemma4-e4b` (Gemma 4 E4B, Google), all Apache-2.0, or any Hugging Face repo id.
  The newer two need transformers 5 while Spectra is pinned to 4, so they run in a separate worker process
  with their own libraries (`scripts/setup_llm_env.sh`, `VSA_VERIFY_PYTHONPATH`); Colab sets this up for you.

**Which model is best for your videos?** The optional Colab cell *Compare second-check models* (or
`python scripts/compare_models.py labels.jsonl --models qwen2.5-7b qwen3.5-9b gemma4-e4b` on a GPU) runs every
moment you labelled through each model and reports how often each agrees with you, how many false flags it
caught and how many real flags it would have hidden.

**Describe the video and its speakers.** Choose a *Type of video* when uploading (customers can too, on
the upload page), and in a report use **Video and speakers** to name each speaker and set their role
(journalist / analyst, anchor, politician, official, religious speaker, activist, interviewee, satirist).
**Save and re-run second check** runs only the second check again with that context, in the background.
The context tells the model what kind of speech it is reading, so political analysis and reported views
are not mistaken for endorsement. It is never a reason on its own: the prompt forbids keeping or rejecting
a flag because of who the speaker is or how well known they are, and scores are never lowered for a
name. Names, roles and the type of video appear in the report, the customer link and the PDF.

**Your labels are the test set.** In each flag's dialog, mark moments **✓ Correct** or **✗ False flag**.
A false flag leaves the report, a correct one stays even if the second check rejected it. Then use
**Download my flag labels** under Recent analyses (before Colab stops) and measure accuracy:

```bash
python scripts/evaluate.py spectra-labels-*.jsonl
```

It prints, per category, the share of flags that were correct before and after the second check,
and how many false flags the check caught or correct flags it lost. Collect a few hundred labels
before trusting the numbers.

## Speaker separation

Every sentence is attributed to a speaker, and segments are split at the exact
word where the speaker changes. The report then gives each speaker their own
profile — speaking time, sentiment, strongest emotion, risk score, flagged
categories and delivery — so you can see *who* said the harmful part. In the
dashboard you can rename speakers ("Host", "Guest") and filter the transcript
by speaker.

* **Default (no account needed):** SpeechBrain ECAPA voice embeddings on 1.5 s
  windows, clustered by cosine similarity. The number of speakers is detected
  automatically.
* **More accurate (handles overlapping speech better):** pyannote.
  `pip install pyannote.audio`, accept the terms at
  https://huggingface.co/pyannote/speaker-diarization-3.1, then set
  `VSA_HF_TOKEN=<your token>`. It is picked automatically when the token is set.
* If you know how many people speak, choose it in the upload form (or
  `--speakers 2` on the CLI). This is the single biggest accuracy boost.
* If speaker separation fails for any reason, the analysis still completes
  without it and the report says why.

**Non-English speech (e.g. Urdu, Sindhi, Arabic)** is transcribed in the original
language *and* translated to English by Whisper. Pakistani Urdu is often
detected as Hindi (and written in Devanagari), so the upload page has a
**Language** picker; on a GPU Whisper `large-v3` is used for far better
transcription and translation. The English-trained
classifiers analyse the translation; the dashboard shows both.

## The categories

* **Hate & identity bias (18):** misogyny, misandry, antisemitism, Islamophobia,
  anti-Christian, anti-Hindu, sectarianism, other religious hatred, racism,
  xenophobia, ethnic/tribal hatred, homophobia, transphobia, ableism, ageism,
  casteism, classism, body shaming
* **Harmful speech (12):** dehumanisation, incitement to violence, threats, calls for violence against the state, violent separatism,
  harassment, extremism, encouraging self-harm, identity attack, severe
  toxicity, profanity, sexually explicit language
* **Rhetoric & manipulation (11):** stereotyping, conspiracy theory,
  fear-mongering, us-vs-them polarisation, propaganda, manipulation/gaslighting,
  condescension, verbal aggression, sarcasm, unsupported claims, politically charged
* **Prosocial (5):** counter-speech, empathy, respect/inclusiveness, hope, constructive criticism
* **Criticism of institutions (5, informational — never counted as risk):**
  the government/politicians, the military/security agencies, the
  courts/judiciary, the state/country itself, religious authorities
* **Speech context (1):** quoting or describing others' views

Calls for violence, rebellion or attacks against the state, and calls to break
up the country by force, are in **Harmful speech** (now 12) and do count as risk.
Criticising institutions is normal political speech, so the two are kept apart:
the report shows *who* is criticised without treating dissent as a threat.

Together with 3 sentiment scores, 28 text emotions, 7 toxicity signals, hate,
irony, 4 vocal emotions, 7 facial expressions, 7 prosody features, fused
emotions and words-vs-delivery mismatch, each segment is described by **100+
parameters**.

### Adding your own category

No code changes — add an entry to `config/categories.yaml`:

```yaml
  - id: anti_pashtun
    label: Anti-Pashtun prejudice
    group: hate
    hypotheses:
      - "This text expresses hatred or prejudice against Pashtun people."
    targets: [pashtun, pashtuns, pathan, pathans, pakhtun]
```

Then test it instantly with **Test with text instead** on the home page, or
`python cli.py --text "your sentence"`.

### Reducing false positives

Zero-shot models tend to over-fire on *any* mention of a group. Three checks
keep scores honest for the hate categories:

1. **Corroboration** — the zero-shot score is scaled by how strongly the
   dedicated hate/toxicity models agree (`zero_shot_floor`).
2. **Target detection** — if no word naming the group appears, the score is
   reduced (`target_absent_penalty`).
3. **Counter-speech** — someone *condemning* Islamophobia is not Islamophobic;
   strong counter-speech with weak hate signals lowers the score
   (`counter_speech_dampening`).

4. **Context windows** — categories are judged on 2–4 neighbouring sentences of
   the same speaker (≥ 25 words), never on a lone fragment. Each sentence keeps
   its own toxicity signals, so a window score is localised to the sentence that
   earned it. Evidence shows the sentence *and* its context.
5. **Calibration** — zero-shot models say "yes" too easily, so each group has a
   floor (`calibration_floor`): rhetoric and prosocial scores below 0.5 count as 0.
6. **Contradictions** — a sentence can't be both hate and counter-speech: strong
   hate/toxicity signals cancel the counter-speech reading, weak ones cancel the hate.
7. **Quoting** — a *Speech context* detector spots when the speaker describes or
   quotes others' views ("they teach that…") and lowers concern scores there,
   (hateful wording only partly weakens this, because quoting a hateful view
   naturally uses hateful words).
8. **Attribution on record** — every sentence is labelled *own view*, *possibly
   quoting* or *quoting others*; the label appears in the transcript, evidence,
   summary ("2 of the 5 flagged moments are the speaker quoting others") and
   JSON. Quoted moments count at half weight in the risk score. A reviewer can
   correct any label in the transcript, and the report is re-scored instantly
   (`POST /api/rescore`), with the correction marked "set by you".

All weights and thresholds live at the top of `categories.yaml`.

## Customer share links

Send a customer a link to **only the analysis view** of one video: no upload page, no history, no other
customers' reports, no editing. The link works until the time you choose and then stops.

```
customer ──▶ spectra-view Worker (Cloudflare, always on) ──▶ private R2 bucket
                                                              shares/{token}.json   expiry, title, options
you ──▶ Spectra (Colab) ── "Share with customer" ──uploads──▶ reports/{token}.json  customer copy of the report
                                                              videos/{token}.mp4    browser-playable video
```

* **Links keep working when Colab is off.** Customers never reach the Spectra app; a small Cloudflare
  Worker serves the shared copy from R2.
* **Video in R2, report in R2.** The report is a small JSON file, so it sits next to the video in the same
  private bucket. Nothing needs a database, and both expire together.
* **Expiry is enforced on every request** (page, report and every video chunk). An hourly cleanup also
  deletes expired links' files. You can change a link's expiry or delete it at any time.
* **Links can't be guessed:** each has a random 32-character token (192 bits).
* **Customers see a cleaned copy:** raw model outputs, server paths and internal ids are removed;
  reviewer corrections you made are kept. The video is converted to H.264 MP4 so it plays on any phone.
* **Free tier:** R2 gives 10 GB of storage with free downloads; Workers allow 100,000 requests a day.
  Cloudflare may ask for a card when you turn on R2, but stays free within those limits.

### One-time setup (about 15 minutes, all in the browser)

1. **Cloudflare account.** Sign up at dash.cloudflare.com. Open **Workers & Pages** once and pick your
   free `workers.dev` subdomain. Open **R2** and turn it on.
2. **Token for GitHub to deploy the viewer.** *My Profile → API Tokens → Create Token → "Edit Cloudflare
   Workers" template*. Check that **Workers R2 Storage: Edit** is in the list. Create it and copy it.
   Copy your **Account ID** from the right-hand side of the Workers & Pages overview.
3. **Add them to GitHub.** Repository → *Settings → Secrets and variables → Actions → New repository secret*:
   `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID`.
4. **Deploy the viewer.** *Actions → Deploy customer viewer → Run workflow*. It creates the
   `spectra-reports` bucket and prints the viewer address, e.g. `https://spectra-view.<you>.workers.dev`.
   It redeploys automatically when the viewer changes.
5. **Key for Spectra to upload.** Cloudflare → *R2 → Manage R2 API Tokens → Create API token* →
   permission **Object Read & Write**, limited to the **spectra-reports** bucket. Copy the
   *Access Key ID* and *Secret Access Key* (shown once).
6. **Add them to Colab.** 🔑 *Secrets* panel, Notebook access on:

   | Secret | Value |
   |---|---|
   | `R2_ACCOUNT_ID` | your Cloudflare Account ID |
   | `R2_ACCESS_KEY_ID` | from step 5 |
   | `R2_SECRET_ACCESS_KEY` | from step 5 |
   | `SHARE_BASE_URL` | the viewer address from step 4 |
   | `APP_PASSWORD` | a password for the Spectra app itself (recommended) |

   Run cell 2 again; it prints `Customer share links: on`.

### Protection against copying

No web page can stop a screenshot or a phone camera, so the viewer relies on deterrence:

* **Recipient name:** the customer name set when sharing appears on the opening screen and in the
  footer ("Prepared for …"). There is no watermark over the report.
* **No casual copying:** text selection, copy, right-click, drag, save (Ctrl/Cmd+S), view-source and
  print are blocked; printing produces only a notice. The video has no download button, picture-in-picture
  or casting.
* **Data only through the page:** the report data and the video refuse requests that don't come from the
  viewer page itself (opening them directly or embedding them elsewhere gets 403), and are never cached.
* **Code can't be lifted:** at deploy time the viewer's JavaScript is merged, obfuscated and minified
  (`cloudflare/protect.mjs`); the readable source stays in this private repo.
* **Agree before viewing:** the customer must tick "I agree" to confidentiality terms before anything
  loads. The Worker enforces it (the report and video are refused without the agreement cookie), and logs
  when they agreed and how often the report was opened; the Share window shows this for each link.
* **Short links by default:** new links last 3 days unless you choose otherwise; extend them any time.

### Sharing a report

Open an analysis → **Share with customer** → set the title, how long the link works (hours or days),
whether to include the video and whether the customer may download the JSON → **Create link** → **Copy**.
The same dialog lists every link for that analysis, with **Change expiry** and **Delete link**.

Keys stay in Colab Secrets and GitHub Secrets only; never paste them into the notebook or commit them.

## Customer uploads

Customers send files at **https://spectra-upload.vercel.app** (folder `portal/`, deployed by Vercel).
They need an upload code you create in Spectra: *Customer uploads → Upload codes* (who it's for, days
valid, number of files, max size). **Copy message for the customer** gives a ready-to-send text with the link.

* The site has no keys. Files stream through the `spectra-view` Worker (`cloudflare/src/intake.js`) into
  the private R2 bucket in 32 MB pieces, so large videos and weak connections work.
* Only video and audio get in: the extension, the declared type and the file's first bytes are checked;
  anything else is refused and doesn't use up the code. Only the upload site's address may send files.
* Uploads appear in Spectra's **Customer uploads** inbox with the customer's name, email, language,
  speaker count and notes. **Analyze** downloads the file and runs it with their language and speakers.
* Files are deleted automatically 14 days after upload (`INTAKE_RETENTION_DAYS`), or with **Delete file**.
* Colab secret `PORTAL_URL` = `https://spectra-upload.vercel.app` makes codes come with a link.

## Use it online for free (Google Colab)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ahmeds168/video-sentiment-analyzer/blob/main/spectra_colab.ipynb)

1. Click the badge and sign in with a Google account.
2. **Runtime → Change runtime type → T4 GPU** (free).
3. First time only: add a read-only GitHub token as a Colab secret named
   `GITHUB_TOKEN` (steps are in the notebook).
4. **Runtime → Run all**. After ~4 minutes the last cell prints a link to the app
   — it also opens on your phone.

The free GPU makes analysis several times faster than a CPU server. Colab
sessions end after ~90 minutes idle or ~12 hours, so run it when you need it and
download the JSON reports you want to keep.

### Keeping the models in Google Drive

Cell 2 has a **KEEP_MODELS_IN_DRIVE** switch (on by default). The first analysis saves the models (about
3 GB) to *My Drive / Spectra / model-cache*; later Colab sessions load them from there instead of
downloading them again. Colab asks you to allow Drive access once per session. Untick it to download
fresh each session instead; delete the folder in Drive to free the space.

## Free GPUs on Kaggle

`spectra_kaggle.ipynb` runs the same app on Kaggle's free GPUs (about 30 GPU hours a week, a visible
quota instead of Colab's hidden limits). In Kaggle: *Create → New Notebook → File → Import Notebook*
and upload `spectra_kaggle.ipynb`. Then, once: verify your phone number, add `GITHUB_TOKEN` (and the
optional R2 / password secrets) under *Add-ons → Secrets* and tick them for the notebook, and set
*Accelerator → GPU T4 x2* and *Internet → On*. Each time, run cells 1-3; cell 3 prints the app link.
Models download again each session. Stop the session when you're done: idle time counts against the
weekly quota.

## Run on Modal (GPU only while it works, no notebook to keep open)

`deploy/modal_app.py` runs Spectra on [Modal](https://modal.com), billed by the second:

* **Dashboard**: a small CPU container at `https://<your-workspace>--spectra-web.modal.run`. It sleeps
  when nobody uses it and wakes in a few seconds.
* **Analysis**: an L4 GPU (about US$0.80 an hour) that starts only for a job and stops two minutes after
  the last one. Jobs run one at a time and queue. The models are built into the app's image
  (`deploy/prefetch_models.py`), so a new GPU container starts with them already on disk.
* **Automatic inbox**: every 5 minutes a tiny job checks the customer upload inbox and starts the
  analysis of each new upload with the choices the customer made. The report waits in *Recent analyses*,
  and you still review it and send the link. A failed upload is retried once automatically, then waits
  for you. Set `VSA_NTFY_TOPIC` to get a phone alert when a report is ready.

Modal's free Starter plan includes US$30 of compute a month, roughly 35 hours of L4 time.

**One-time setup (about 10 minutes, in the browser):**

1. Sign up at modal.com (GitHub sign-in works).
2. *Settings → API Tokens → New Token* in Modal. In GitHub (*Settings → Secrets and variables →
   Actions → New repository secret*) add the two values as `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`.
3. Add the app settings as GitHub repository secrets too, with these names (the same values as the
   Colab secrets). Each deploy copies them into a Modal secret called `spectra`, so nothing is typed
   into Modal:
   * The Modal dashboard runs **without a password**, so anyone who has its link can open it, run
     analyses on your GPU credit and see reports. A `VSA_PASSWORD` secret is not copied to Modal.
   * `HF_TOKEN`: a Hugging Face read token (ShieldGemma 2; accept Google's terms first).
   * `VSA_R2_ACCOUNT_ID`, `VSA_R2_ACCESS_KEY_ID`, `VSA_R2_SECRET_ACCESS_KEY`, `VSA_SHARE_BASE_URL`: share
     links and the customer inbox (`VSA_R2_BUCKET` only if you set `R2_BUCKET` in Colab).
   * `VSA_PORTAL_URL` (e.g. `https://spectra-upload.vercel.app`) and `VSA_LICENSE_PROFILE` (`commercial`
     for paid client work).
   * Optional: `VSA_ENABLE_VERIFY` = `1` for the second check, `VSA_NTFY_TOPIC` for alerts,
     `VSA_AUTO_ANALYZE` = `0` to turn the automatic inbox off.

   The Colab names work as well (`R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`,
   `R2_BUCKET`, `SHARE_BASE_URL`, `PORTAL_URL`, `LICENSE_PROFILE`, `NTFY_TOPIC`); the `VSA_` name wins if both are set.
   To change a setting later, update the GitHub secret and run the workflow again.
4. GitHub *Actions → Deploy to Modal → Run workflow*. The first build takes longer than before, because it
   downloads the models (about 14 GB) into the image. The log ends with the dashboard link. After that
   it redeploys by itself when the app changes; a deploy that changes only the app code reuses the models
   and takes a minute or two.

Only the frame safety check (ShieldGemma, 8.6 GB, used when frames are flagged) still downloads at run
time, once, into the Modal volume. A model you swap in through a `VSA_*_MODEL` setting also downloads at
run time; add it to `deploy/prefetch_models.py` to build it in. Customers should
upload through the upload website: very large files sent straight to the dashboard can time out.
To stop all spending, open the app in Modal and press *Stop*. Colab and Kaggle keep working as before.

### Long files in parts

On Modal a file longer than 15 minutes (`VSA_SPLIT_LONGER_THAN`, in seconds) is analysed in parts
side by side instead of in one long pass (`app/chunked.py`, `app/pipeline/chunking.py`):

1. ffmpeg finds the pauses, and the file is cut at the pause nearest each planned cut into parts of at
   most 10 minutes (`VSA_PART_SECONDS`). Each part reaches 5 seconds past its cuts (`VSA_PART_OVERLAP`),
   so a sentence at a cut is heard whole by one part or the other.
2. Up to 4 GPUs work at once (`SPECTRA_PARALLEL_PARTS` when deploying): the job's own GPU takes one share
   of the parts, and helper GPUs (`PartWorker`) take the rest. Modal bills GPU seconds, so a 2-hour file
   finishes in about the time of one part (plus cutting and merging) for about the same cost as one pass;
   the cap keeps one huge file from using up the credit all at once.
3. The parts are merged into one report: every time is moved by its part's start, so each flag still
   links to the right second; each passage in an overlap is kept once; the parts' speakers are matched by
   voice (SpeechBrain ECAPA), so "Speaker 2" is the same person all the way through; and the risk score
   and every total are worked out again from the merged passages, never averaged from the parts. The
   second check then runs once over the whole report.

The report's `meta.parts` records the cuts, the number of GPUs and each part's language. Shorter files,
Colab, Kaggle and text-only checks keep the single pass. `SPECTRA_PARALLEL_PARTS=1` turns splitting off.

## Analyse from a link

In the dashboard, open **Or paste a link** under the upload box and paste a YouTube, X, Facebook,
Instagram, TikTok, Dailymotion, Vimeo, SoundCloud, Twitch or Rumble link. The analysis server
downloads it with [yt-dlp](https://github.com/yt-dlp/yt-dlp), far faster than downloading it to a
phone and uploading it again. Optional **From / To** times (`1:30`, `1:02:03`) fetch only that part;
**Audio only** is quicker still (it skips the face and on-screen checks). Video is fetched at up to 720p.
Only links to those sites are accepted, so the box can't be used to make the server fetch other addresses.
Use it only for videos you have the right to analyse; downloading may be against a site's terms.

If YouTube refuses the server ("Sign in to confirm you're not a bot"), export your YouTube cookies
as a `cookies.txt` file (Netscape format, e.g. with a "Get cookies.txt" browser extension, ideally
from a spare Google account) and store its text as the secret `VSA_YTDLP_COOKIES` (GitHub secret
`VSA_YTDLP_COOKIES` or `YTDLP_COOKIES` for Modal; a Colab secret mapped to that variable otherwise).

If GitHub says "Value is too large" (secrets are limited to 48 KB), keep only the YouTube and Google
lines and compress them; the app accepts the result as the secret value:

```
grep -E '^#|youtube\.com|google\.com' cookies.txt | gzip -9 | base64 -w0 | sed 's/^/gz:/' > secret.txt
```

On a Mac use `base64 | tr -d '\n'` instead of `base64 -w0`. Paste the contents of `secret.txt` as the secret.

Unless **Audio only** is ticked, a link is fetched with its video. Signed in with cookies, YouTube sometimes
sends the server the sound but no picture; Spectra then asks YouTube's TV and Safari players as well, and if
there is still no picture it analyses the sound and adds "(audio only: the site didn't send the video)" to the
title, so the report never pretends to be a video. Lines starting `[yt-dlp]` in the Modal logs say why.

## Always-on free hosting (Oracle Cloud)

Oracle's *Always Free* Ampere A1 VM (2 CPUs, 12 GB RAM) runs Spectra 24/7 at no
cost — slower than Colab's GPU (a 5-minute video takes roughly 10–20 minutes).

1. Sign up at oracle.com/cloud/free (a card is needed for verification; Always
   Free resources are not charged).
2. **Compute → Instances → Create instance**: image **Ubuntu 24.04**, shape
   **Ampere → VM.Standard.A1.Flex, 2 OCPU, 12 GB**, boot volume 100 GB.
   Download the SSH key, create.
3. Open the instance → **Subnet → Default Security List → Add Ingress Rules**:
   source `0.0.0.0/0`, TCP, destination port `80`.
4. Connect (the **Cloud Shell** button in the Oracle console works from a phone):
   `ssh -i key.pem ubuntu@<public-ip>`, then run:

   ```bash
   export GITHUB_TOKEN=<read-only token for this repo>
   curl -fsSL -H "Authorization: Bearer $GITHUB_TOKEN" \
     https://raw.githubusercontent.com/Ahmeds168/video-sentiment-analyzer/main/deploy/oracle-setup.sh | bash
   ```

   It installs Docker, builds the app, protects it with a password and prints
   the link and password. Run the same command again to update.

Oracle may reclaim Always Free VMs that stay almost completely idle for 7 days,
and "Out of host capacity" when creating means trying another availability
domain or later. A paid Hugging Face Space also works (*Actions → Deploy to
Hugging Face Space* with an `HF_TOKEN` secret and `HF_SPACE` variable), as does
any VPS with Docker. Set `VSA_PASSWORD` to protect any public deployment.

## Run it locally

Requires Python 3.10+ and [FFmpeg](https://ffmpeg.org/download.html) on PATH.

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

Open http://localhost:8000. The first analysis downloads the models (about
3 GB, cached in `~/.cache/huggingface`); later runs start immediately.

**Docker**

```bash
docker build -t spectra .
docker run -p 8000:8000 -v spectra-data:/app/data spectra
```

**Command line**

```bash
python cli.py speech.mp4 -o report.json            # full analysis
python cli.py speech.mp4 --mode fast               # screen first, faster
python cli.py interview.mp4 --speakers 2           # known number of speakers
python cli.py --text "Women shouldn't be allowed to vote."
```

### Speed

On a laptop CPU a 5-minute video takes roughly 3–6 minutes in thorough mode
(the zero-shot step is the heaviest: ~50 hypotheses × every segment). An NVIDIA
GPU makes it 5–10× faster. **Fast mode** runs the fine-grained checks only on
segments that the cheap models flag as negative, toxic or mentioning a group.

### Configuration (environment variables)

| Variable | Default | Purpose |
|---|---|---|
| `VSA_DEVICE` | `auto` | `cpu`, `cuda` or auto-detect |
| `VSA_MODE` | `thorough` | default mode |
| `VSA_WHISPER_MODEL` | `auto` | `auto` = `large-v3` on a GPU (much better Urdu/Hindi), `small` on CPU; or any size |
| `VSA_LANGUAGE` | `auto` | speech language code (`ur`, `hi`, `pa`, `sd`, `ps`, `en`…); also a picker on the upload page |
| `VSA_ZERO_SHOT_MODEL` | `MoritzLaurer/deberta-v3-base-zeroshot-v2.0` | use `…-large-zeroshot-v2.0` for higher accuracy on GPU |
| `VSA_TRANSLATE` | `1` | translate non-English speech to English before analysis |
| `VSA_ENABLE_AUDIO` / `VSA_ENABLE_VISUAL` | `1` | turn voice / face analysis off |
| `VSA_FRAMES_PER_SEGMENT` | `3` | frames sampled per segment for face analysis |
| `VSA_MAX_UPLOAD_MB` | `500` | upload limit |
| `VSA_DATA_DIR` | `./data` | uploads and saved reports |
| `VSA_DIARIZATION` | `auto` | `embedding`, `pyannote` or `off` |
| `VSA_NUM_SPEAKERS` | `0` | fixed speaker count (0 = detect) |
| `VSA_MAX_SPEAKERS` | `8` | upper limit when detecting |
| `VSA_DIARIZATION_THRESHOLD` | `0.65` | lower = splits voices more eagerly |
| `VSA_SPLIT_LONGER_THAN` | `900` | on Modal, analyse files longer than this (seconds) in parts on several GPUs (0 = never) |
| `VSA_PART_SECONDS` | `600` | longest part of a long file |
| `VSA_PART_OVERLAP` | `5` | seconds each part reaches past its cuts |
| `VSA_SPEAKER_MATCH_THRESHOLD` | `0.55` | how alike two parts' voices must be to count as one speaker (lower = stricter) |
| `VSA_HF_TOKEN` | — | enables pyannote |
| `VSA_PASSWORD` | — | password-protect the whole app (HTTP Basic auth) |
| `VSA_LICENSE_PROFILE` | `research` | `commercial` = only commercially licensed models |
| `VSA_ENABLE_VISUAL_CONTENT` | `1` | frame check for disturbing imagery |
| `VSA_ENABLE_NATIVE_ABUSE` | `1` | Urdu/Punjabi/Hindi abuse word list |

Every model name can be swapped too (`VSA_SENTIMENT_MODEL`, `VSA_EMOTION_MODEL`,
`VSA_HATE_MODEL`, `VSA_IRONY_MODEL`, `VSA_SER_MODEL`, `VSA_FACE_MODEL`, `VSA_DETOXIFY`).

## API

Interactive docs at `/docs`.

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/analyze` | multipart `file` (+ `mode`, `num_speakers`) → `{job_id}` |
| `GET` | `/api/jobs/{id}` | status, progress, stage and the report when done |
| `GET` | `/api/jobs/{id}/media` | the uploaded file |
| `POST` | `/api/analyze-text` | `{"text": "..."}` → report (text models only) |
| `POST` | `/api/rescore` | `{report, overrides: {segment_id: quoted\|own\|auto}}` → updated report |
| `GET` | `/api/categories` | the active taxonomy |

The report contains `meta`, `overall` (risk score 0–100, summary, flags, every
category with peak / mean / prevalence / evidence with timestamps and speaker,
emotions, delivery, face, and `speakers` — one profile per speaker) and
`segments` (every score for every sentence, with its speaker).

## Tests

```bash
pip install -r requirements-dev.txt soundfile
pytest -q
```

The tests replace the neural networks with deterministic fakes, so they run in
seconds and check scoring, fusion, fast-mode screening, aggregation, speaker splitting, clustering,
per-speaker profiles and the API.

## Licences & commercial use

On Colab, add a secret **`LICENSE_PROFILE`** = `commercial` (cell 2 prints which profile is active).
Set **`VSA_LICENSE_PROFILE=commercial`** before offering Spectra as a paid
service. It uses only models whose licences clearly allow paid use:

| Part | Research (default) | Commercial |
|---|---|---|
| Fine categories | `deberta-v3-base-zeroshot-v2.0` (some non-commercial training data) | `deberta-v3-base-zeroshot-v2.0-c` |
| Hate-speech model | Dynabench RoBERTa (no licence stated) | off — zero-shot + Detoxify cover it |
| Sarcasm model | Cardiff irony (no licence stated) | off — zero-shot covers it |
| Voice emotion | wav2vec2 on IEMOCAP (research data) | off — pitch, loudness, pauses still analysed |
| Facial expression | ViT on FER2013 (licence unclear) | off |
| Speech-to-text, sentiment, 28 emotions, toxicity, speakers | MIT / CC BY 4.0 / Apache-2.0 | same |

The sentiment model is CC BY 4.0, so the app shows its credit under **Models &
licences** at the bottom of every page (also at `/api/credits` and in each
report's `meta.credits`). Any part can be switched back on explicitly
(`VSA_ENABLE_VISUAL=1`, `VSA_ENABLE_VOICE_EMOTION=1`, `VSA_ENABLE_HATE_MODEL=1`,
`VSA_ENABLE_IRONY_MODEL=1`) once you have a licensed replacement. Licence
information was taken from the model cards in November 2026 — re-check them and
get legal advice before launch.

## Limitations & responsible use

* Scores are **probabilistic estimates**, not verdicts. Review flagged moments
  yourself before acting on them — especially anything affecting a person.
* Classifiers are trained mostly on English social-media text. Translated speech,
  dialects, code-switching, satire and in-group reclaimed language reduce accuracy.
* The models carry biases from their training data and can over- or under-flag
  some groups. Tune thresholds on your own labelled examples.
* Speaker separation can confuse similar voices or very short turns, and the
  default backend gives overlapping speech to one speaker. Setting the speaker
  count or using pyannote helps.
* Facial expression ≠ felt emotion, and voice emotion uses only four classes.

## Licence

Copyright © 2026 Syed Ahmed Ali Shah. All rights reserved. This is proprietary
software: no permission is granted to use, copy, modify, host or build on it
without written permission — see [LICENSE](LICENSE). Open-source models and
libraries it uses remain under their own licences.
