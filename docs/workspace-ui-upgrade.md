# Research workspace UI upgrade

The interface retains Analyze, Models, Training, research consent, image-type
recognition, candidate masks, image replacement/removal, notes and JSON export.
The existing frontend edits were carried into this upgrade. Local model-card,
model-manifest and ONNX artifact changes are separate and are not part of this
UI commit. No clinical inference or clinical approval is enabled.

## Viewer, workflow and results

- A shared image/overlay layer supports bounded pan and zoom without separating
  candidate masks from the original image. Use buttons or mouse wheel to zoom;
  drag/touch-pan or arrow keys to pan; `+`, `-` and `0` provide keyboard control.
  Fit resets the view, including translation. Full-screen includes an exit
  button and Escape handling where supported by the browser.
- Candidate controls include visibility, opacity and original-image comparison.
  These change display only, not the inference output or mask bytes in export.
- Four workflow steps distinguish file selection, format/decode checks and
  research consent, submission, and review. File checks do not claim that a
  model is compatible with the image's actual anatomy or preparation.
- Stop waiting aborts the browser request and fences late responses. It does
  not promise cancellation of native inference already running on the server.
  Removing or replacing a file invalidates pending results and clears overlays.
- Results distinguish accepted identification, candidate highlighting,
  abstention and unassessed findings. Versions and uncalibrated scores are
  available in provenance details. No candidate or an empty overlay is not
  interpreted as a negative diagnosis. JSON export includes the current local
  note and forces `research_only: true` and `clinical_use: false`.
- Layouts stack on narrow screens, keep the toolbar available and permit
  scrolling the training table with keyboard focus. Service failures clear old
  model/training cards instead of leaving them presented as current.

## Connect the jobs dashboard

The browser calls the same-origin `frontend/api/jobs.js` proxy. The proxy calls
the Phase 20 cloud service; it does not send jobs to the image-analysis API.
The following values belong in server environment settings (see
`frontend/.env.example`):

| Variable | Purpose |
| --- | --- |
| `CLOUD_API_URL` | HTTPS origin of the deployed private research cloud API |
| `CLOUD_API_TOKEN` | Cloud API bearer credential, at least 32 characters |
| `CLOUD_DASHBOARD_KEY` | A different random operator access key, 32–256 characters |

The dashboard stays unconfigured when these are absent or invalid. It requires
operator unlock before listing jobs, models or submitting input digests. Only
the dashboard key is entered into the operator's browser; the cloud API token
stays server-side. The key is retained in tab memory only, not browser storage.
Lock clears access and displayed queue records. Use HTTPS and restrict
deployment access to trusted research operators. This shared-key boundary is
for one trusted operator group; it is not tenant separation or enterprise SSO.
Generate a separate random key, for example with Node's standard crypto API:

```text
node -e "console.log(require('node:crypto').randomBytes(32).toString('hex'))"
```

Apply the additive queue migration in the target research environment before
deploying the upgraded cloud API:

```text
python -m imaging_core.cloud_service initialize
```

Initialization adds `created_at` and a recent-jobs index without deleting jobs.
Existing records receive migration-time timestamps; original submission times
cannot be recovered from the older schema. Only new job timestamps represent
their original insertion time. Queue ordering is stable by timestamp and UUID.

The authenticated cloud API adds `GET /v1/job-models` and cursor-paginated
`GET /v1/jobs?limit=50&before=<job-id>`. Existing submission and per-job status
routes retain their behavior. The proxy validates requests and responses,
does not follow upstream redirects, limits submission JSON to 2 KB, and never
automatically retries a submission. After a timeout, refresh before resubmitting
because acceptance may already have happened. Identical model/input/device
requests reuse the existing idempotent job, including terminal jobs.

The dashboard shows actual queue states and attempt counts. Recent jobs refresh
every ten seconds while the view and tab are visible. Navigating away stops
polling. Viewing older pages pauses automatic refresh to preserve the history
being reviewed; Refresh returns to current recent jobs. Counts cover loaded
records, not the whole database. Polling preserves an in-progress form's device
choice and input digest. Done jobs expose an immutable object key for copying;
authorized storage tools retrieve the result. No signed public download URLs
are created, and no worker exception text is exposed.

Submission accepts an existing prepared NPY object's SHA-256 digest and an
explicitly qualified model/device from the cloud allowlist. It does not convert
the uploaded PNG/JPEG into a model tensor or upload arbitrary files to GCS.
This preserves model-specific preprocessing and the content-addressed input
contract. No GPU availability, model compatibility or job progress percentages
are invented by the UI.

## Development and verification

```text
cd frontend
npm ci
npm test
npx playwright install chromium
npm run test:e2e
npm run dev
```

The local server binds to `127.0.0.1:4173` and executes the same proxy handlers;
it does not automatically load environment files or provide fake API responses.
Set environment variables explicitly. If browser downloads are unavailable,
the local tests can use an installed Chrome through `PLAYWRIGHT_CHANNEL=chrome`.
CI installs the Playwright Chromium version and runs both desktop and mobile
emulation, plus the Python suite with disposable PostgreSQL.

Browser tests use explicitly synthetic images and controlled API responses.
They verify navigation, consent, upload/decode, pan/zoom, touch events, keyboard
controls, full-screen, mask alignment/opacity/comparison, provenance/export,
abort/stale-response handling, offline recovery, job access/submission/filtering,
pagination/polling and responsive widths from 320 to 1440 pixels. Automated axe
checks cover the tested views and result/queue states. These checks are not a
full accessibility certification, physical mobile-device validation, real GPU
execution or end-to-end validation of a deployed cloud worker and GCS bucket.

Live cloud operation still requires deployment of the cloud API/workers,
configured environment settings, a migrated queue, qualified models and shared
storage. This change does not deploy cloud infrastructure or merge into main.

## Verification record — 2027-01-01

- 19 Node proxy tests passed, including existing inspection/analysis controls
  and new jobs access, validation, upstream authentication and failure handling.
- 24 Playwright browser tests passed in installed Chrome, split across desktop
  and touch-enabled mobile emulation. Responsive checks covered widths of
  320, 375, 768, 1024 and 1440 pixels. Screenshots were visually inspected.
- Automated axe checks found no violations in the tested workspace, model,
  training, locked/unlocked jobs and result-detail states after contrast and
  focusability fixes. This does not establish full WCAG conformance.
- 251 cumulative Python CPU/API tests passed, plus 15 subtests; the existing
  two-real-CUDA-GPUs test was explicitly skipped on this CPU machine.
- Six live PostgreSQL tests passed against the existing Neon research project,
  including recent-job pagination and additive migration of the previous queue
  schema. All temporary test schemas were removed. Application tables were not
  migrated as part of verification.
- JavaScript/Python syntax and Git whitespace checks passed. Browser test APIs,
  masks and images were synthetic fixtures; no live GPU/GCS worker validation
  or physical mobile-device testing is claimed.
