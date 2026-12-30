# One workspace, Vercel frontend, Render backend

See [local lesion training](local-lesion-training.md) for the published polyp improvement and the pending brain/chest/abdomen CPU training queue.

## Experimental recognition and candidate highlighting

The workspace now includes an explicit **Experimental model analysis** checkbox. With it enabled, **Analyze research image** calls a separate authenticated research endpoint. It does not enable or bypass the existing reviewed inference router. All outputs explicitly disable clinical use.

The locally trained image-type classifier covers AbdomenCT, BreastMRI, CXR, ChestCT, Hand X-ray, HeadCT, and ColorectalEndoscopy. This is limited dataset-based image-type recognition, not universal body-part recognition. It does not cover leg images, brain MRI, arbitrary views, or every modality. Notes and region selections are user context and do not force the prediction.

An experimental polyp candidate mask is available only for recognized colorectal endoscopy. It was trained against actual Kvasir-SEG segmentation annotations. It does not produce faulty-area masks for other regions. The current 128x128 texture mask is a coarse research candidate, and normal-image specificity is unmeasured because the segmentation dataset contains polyp-positive images only.

Blank/low-detail images and inputs outside the learned acceptance range can produce an abstention. The guard uses regularized within-class distances in learned features and thresholds fitted on training/validation data. Unknown-image rejection is not guaranteed; model scores are not calibrated clinical probabilities.

Train the two CPU models from the public, attributed datasets:

```powershell
$env:OPENBLAS_NUM_THREADS = '4'
$env:OMP_NUM_THREADS = '4'
python -m training.train_local_vision --data-root ./local-data --output ./local-runs/vision-001
python scripts/publish_vision.py ./local-runs/vision-001
git add api/artifacts api/data/model-status.json
git commit -m "Publish experimental local vision models"
git push origin main
```

The first command acquires bounded archives, checks MedNIST's published checksum, validates image/mask pairs, groups perceptually identical images into the same deterministic split, trains, selects checkpoints/thresholds on validation data, and reports held-out image-group tests. Patient-level independence is not established. The publisher uploads a prerelease with metrics and provenance and bundles compact checksum-verified weights for Render. Original raw images remain outside Git.

MedNIST is attributed to Bradley J. Erickson/Mayo Clinic and its upstream sources under CC BY-SA 4.0. Kvasir-SEG is restricted to research and education; commercial use requires prior written permission. Model cards preserve these terms and the required Jha et al. (2020) citation. Do not treat repository code licensing as a commercial data/model license.

`POST /v1/images/analyze` and the Vercel `/api/analyze` proxy require an explicit `X-Research-Mode: experimental` header in addition to backend authentication. No image is submitted automatically on upload. Candidate masks are rendered in amber over the uploaded image and can be toggled without re-uploading.

The `frontend/` directory is a dependency-free web interface and two Vercel Node functions. Set the Vercel project's Root Directory to `frontend`, framework to Other, and Node version to 24.x. Deploy `main`. The existing Python API stays in `Dockerfile.api` on Render's Free plan.

Vercel server environment:

- `BACKEND_URL`: `https://medicalimaging-y0jz.onrender.com` (also the default).
- `MEDICAL_API_TOKEN`: the generated Render secret, stored as a Vercel production Secret. Never use a client-public variable for this token.

The browser calls `/api/status` and `/api/inspect` on the frontend. These functions call Render server-side. Requests are not cached, uploads are limited to 4 MB, and the inspection proxy fails closed if authentication is missing. Body-region selection and text are user context, not inferred findings. Context stays in browser memory; the backend receives only the image when inspection is requested.

## Local CPU benchmark

The first completed model is an exploratory whole-image classifier for **28 × 28 pediatric frontal chest X-rays only**. It does not detect body regions or locate lesions. It is not automatically eligible for the reviewed inference router. The original `training/train_configured.py` and `training/readiness_gate.py` checks remain unchanged.

Use Python with NumPy installed, then run from the repository root:

```powershell
$env:OPENBLAS_NUM_THREADS = '4'
$env:OMP_NUM_THREADS = '4'
python -m training.train_benchmark --data-root ./local-data --output ./local-runs/chest-first
```

The script downloads the public PneumoniaMNIST archive from the publisher, verifies its published checksum, quarantines exact cross-split pixel duplicates, trains on the training split, selects checkpoint and threshold on validation data, and evaluates the held-out test once. It saves weights, source provenance, split audit, history, and a disabled model card. It does not fabricate patient identities or claim patient-level independence.

To publish a completed run using an authenticated GitHub CLI:

```powershell
python scripts/publish_benchmark.py ./local-runs/chest-first
git add api/data/model-status.json
git commit -m "Publish evaluated local research benchmark"
git push origin main
```

Weights and evaluation artifacts go into a GitHub prerelease. Raw datasets stay on the PC, outside Git. The published model card includes dataset attribution and limitations. Inference remains disabled until separately reviewed and implemented.

## Deployment automation

Vercel's Git integration deploys `frontend/` from `main`. `.github/workflows/workspace-checks.yml` verifies proxy controls and training gradients.

The `Verify and deploy research backend` workflow runs the API tests on changes to backend code or published model receipts, then triggers Render using the `RENDER_DEPLOY_HOOK_URL` repository secret. It never trains on GitHub or sends data images to GitHub. The hook targets the verified Git commit.

Uploading a checkpoint to a release does not itself deploy inference. The model receipt must be committed to `main`; adding an eligible model runner is a separate reviewed change. New anatomy detectors need region/modality labels. Lesion localization needs appropriate bounding boxes or segmentation masks. Classification scores and attention heatmaps are not lesion boundaries.

## Next datasets

The existing `datasets/registry/` files are candidate and acquisition inventories. Most entries are not training-approved; expired GitHub acquisition artifacts are not local datasets. Expand the research pipeline using appropriate sources per region and modality, recording licenses, annotations, and patient splits. Do not silently combine all imaging modalities into one disease classifier.

## Checks

```powershell
node --test frontend/tests/proxy.test.mjs
python -m unittest discover -s tests -p test_api.py
python -m unittest discover -s tests -p test_research_baseline.py
```

The Free Render service sleeps when idle. The UI handles its wake-up delay and shows connection errors with retry. Nothing in this workspace is intended for clinical diagnosis or treatment decisions.
