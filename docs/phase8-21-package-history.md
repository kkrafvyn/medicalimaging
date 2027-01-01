# Phase 8 starter patch
Add these files to the existing medicalimaging repository on a new branch. No existing files are replaced. Python 3.12 recommended. Run from repository root:

```powershell
 git switch -c feature/phase-8-medical-ai
 python -m unittest discover -s tests -p test_phase8_gate.py
 python scripts/local_lesion_queue.py --python ./local-training-env/Scripts/python.exe --data-root ./local-data --runs-root ./local-runs/lesion-v2
 python scripts/phase8_gate.py --runs-root ./local-runs/lesion-v2 --output ./local-runs/lesion-v2/phase8-audit.json
```
The existing queue needs its documented datasets and environment. Do not pass --publish. The new audit checks receipt hashes and regional router metrics, including missing negative metrics; it does not establish ONNX validity, healthy-patient specificity, clinical safety or publication eligibility. Polyp checks cover only artifact and threshold. Fixtures are synthetic, not model weights. Actual training, full repository integration tests, healthy control acquisition and independent evaluation remain pending. No patient data or model weights included.

## Independent control audit (increment 2)
Run `python -m unittest discover -s tests -p 'test_phase8*.py'`.
Run `python scripts/phase8_controls.py --manifest controls.json --output control-audit.json` using a local, independently reviewed manifest. Schema example (synthetic only):
```json
{"development_patient_ids":["dev-1"],"controls":[{"task":"brain","patient_id":"control-1","study_id":"study-1","outcome":"negative","target_absent_reviewed":true,"compatible_input":true}]}
```
Use consistent pseudonymous patient IDs across development and control cohorts. Outcomes must come from frozen model inference, not manual guesses. The script aggregates repeated studies per patient, reports abstentions separately and computes a conservative Wilson upper bound counting abstentions as failures. It does not acquire controls, run inference, verify clinical labels or authorize publication. Do not commit the manifest or patient data.

## Increment 3: functional volumetric primitives
`imaging_core/volume.py` provides batched slice inference over Z,Y,X volumes, optional intensity windowing, binary mask assembly and physical volume/bounding extent measurements. The caller must supply a trained predictor with correct preprocessing, output geometry and probabilities; this is not a trained model or a native 3D neural network. Use only research data. Run `python -m unittest discover -s tests -p 'test_imaging_volume.py'` with NumPy installed. No existing repository files should be overwritten without reviewing the README and paths.

## Increment 4: regional volume orchestration and lesion extraction
`imaging_core/pipeline.py` dispatches explicit brain FLAIR, lung CT and liver CT tasks to caller-provided predictors. `imaging_core/lesions.py` extracts 6-connected components, per-lesion physical volumes, voxel bounding boxes (exclusive stop), centroids and axis-aligned extents. Optional volume filtering defaults to zero. Requires NumPy and SciPy. Predictors must implement model-specific normalization, resizing and aligned probability restoration; the CT window is applied by the pipeline. FLAIR normalization is the predictor's responsibility. Preparation strings are caller assertions, not verified metadata. These are research primitives, not validated clinical measurements or trained models. Run `python -m unittest discover -s tests -p 'test_imaging*.py'`. Copy individual files into the repository; do not replace its README with this patch README.

## Phase 9 increment 1
Adds an extensible region/modality taxonomy and probability-based anatomy routing adapter with abstention and metadata conflict checks. The predictor is injected; no new model weights or trained full-body coverage are supplied. Legacy label mapping is illustrative and must be checked against the actual model manifest. Threshold defaults are uncalibrated development settings. Existing serving router remains unchanged. Run `python -m unittest discover -s tests` from this package root. Phase 8 training and integration remain pending.

## Phase 9 increment 2
Adds a PyTorch CNN baseline, CSV dataset loader and training/evaluation epoch primitive. CSV columns: path,patient_id,split,region,modality,sequence. Use pseudonymous globally consistent patient identifiers and prepared 2D images; no raw DICOM handling or duplicate-content audit is provided here. Requires torch, Pillow, NumPy and SciPy. No trained weights, training CLI, calibrated thresholds or clinical validation yet. Run `python -m unittest discover -s tests`.

## Phase 10 increment 1
Research-only starter catalog of ten disease targets and explicit compatible inputs. `targets` distinguishes unknown from negative annotations. `DiseaseCNN` and `masked_loss` provide multi-label training primitives; no trained weights, dataset acquisition, CLI, or serving integration is included. Run `python -m unittest discover -s tests` with existing dependencies. Merge README notes rather than replacing upstream README.

### Phase 10 increment 2
Added JSONL disease dataset loader and multi-label training/evaluation epoch with per-class confusion counts excluding unknown annotations. Manifest fields: patient_id, split, path, anatomy (region, modality, optional sequence), annotations (disease ID to true/false/null). Supports prepared 2D images only, not raw DICOM. Real datasets and training remain pending.

## Phase 11 increment 1
Train prepared JSONL data with `python -m scripts.train_disease --manifest data.jsonl --output runs/disease --epochs 10`. Saves best validation-loss weights and validation-derived per-label thresholds; test metrics currently use the default 0.5 threshold. `DiseasePredictor` routes compatible labels and marks unsupported thresholds as not evaluated. Research only; no actual medical training or repository integration performed.

## Phase 12 increment 1
`imaging_core.detection` runs compatible organ-specific injected probability-map predictors, optionally restricts masks to organ ROIs, extracts connected lesions and reports bounding boxes, physical measurements and uncalibrated model scores. `evaluate_boxes` provides label-aware one-to-one IoU matching. Coordinates are voxel ZYX, not patient-world coordinates. No new trained detectors, organ masks, DICOM registration or clinical validation are included. Run `python -m unittest discover -s tests`.

## Phase 13 increment 1
Adds `imaging_core/foundation.py`: local Hugging Face ViT-like checkpoint adapter, checkpoint-specific RGB preprocessing and multi-label transfer-learning head with frozen or trainable encoder. Compatible with the existing masked-loss epoch function when input preprocessing matches the checkpoint. Install transformers separately for local checkpoint loading. CLS-token pooling is only suitable for checkpoints that document it. No pretrained weights, MedSAM integration, checkpoint-specific medical validation or actual fine-tuning are included. Tests use mock encoders.

## Adaptive detection extension (Phase 12/13)
`imaging_core.adaptive` registers multiple evaluated research predictors per organ/finding, ranks compatible experts by supplied validation score, applies an estimated cost budget, runs batches concurrently, retries alternative experts on failure, and escalates positive rapid results or disagreements. Predictors must return aligned ZYX probability maps. Strict majority thresholded voting preserves disagreement counts; absence of a consensus finding is not a negative diagnosis. Architecture names are integration targets, not installed adapters. Validation scores and cost estimates must be supplied by the integrator; no medical weights or GPU benchmarking included. Existing API is unchanged. Run `python -m unittest discover -s tests -q` (44 tests passed with synthetic fixtures).

## Detection adapter increment
Adds torchvision and Ultralytics adapters for supplied models, normalized 2D slice inputs and standardized box outputs. Boxes are not masks and are not passed into voxel voting. Model-specific preprocessing, weights, label mapping, cross-model box fusion and real inference validation remain pending.

## Adaptive increment 3
Adds box_fusion.py: evaluated box expert routing, explicit label mapping, per-slice IoU clustering, one vote per model, support fractions and failure fallback. Box processing is sequential; scores are not calibrated probabilities. No cross-slice tracking or clinical validation. 52 synthetic unit tests passed.

## Adaptive increment 4
Adds tracking.py: one-to-one IoU association of fused slice boxes, optional missing-slice tolerance, voxel ZYX box envelopes and physical extents for regularly spaced aligned volumes. analyze_volume_boxes connects tracking to the existing adaptive box pipeline. Extents are bounding-box estimates, not segmented lesion volume or patient-world coordinates. No real scan validation. 57 synthetic unit tests passed.

## Adaptive V5
`imaging_core.unified.analyze_joint` combines box tracks and mask findings on a shared normalized ZYX grid, with a shared estimated budget. Matching uses canonical finding labels and bounding-box IoU, not proof of lesion identity. Unmatched candidates remain visible; box-only volume is unknown. No prompt-based refinement or clinical validation is implemented. Run `python -m unittest discover -s tests -q` (61 tests passed locally).

## Phase 14 increment 1
Adds `imaging_core.native3d`: trainable binary 3D U-Net baseline, overlapping weighted patch inference with edge padding, and a callable PyTorch volume predictor compatible with the existing adaptive Expert interface. Input must already be normalized and geometrically aligned. Patch dimensions must be at least four. No pretrained weights, native 3D training dataset, V-Net, Swin UNETR, automatic GPU memory probing or mesh reconstruction included yet. Research only. Run `python -m unittest discover -s tests`.

## Phase 14 increment 2
`imaging_core.advanced3d` adds a residual V-Net-inspired model, focal BCE + Tversky loss, gradient clipping training step, marching-cubes mesh in local ZYX millimetres, dimensionality selection heuristic, and CUDA OOM patch-size retry. Optional SwinUNETR factory targets MONAI 1.5 API; install MONAI separately. Mesh requires scikit-image. SwinUNETR and CUDA retry are not runtime tested. Mesh does not include patient-coordinate affine. Training step is not a full dataset/checkpoint pipeline. No clinical performance claims; no weights supplied. Run `OMP_NUM_THREADS=1 python -m unittest discover -s tests -q` (71 tests passed locally).

## Optional enhanced research architectures
`imaging_core.enhanced` provides `EnhancedClassifier(classes)` for anatomy or disease logits, `AttentionUNet2D()` for segmentation logits, and `masked_focal_loss` for partially annotated disease labels. Existing model classes and checkpoints are unchanged. Use the new classes explicitly in training; the existing CLI defaults are unchanged. New weights and comparative medical evaluation are required. 74 local tests passed with synthetic fixtures.

## Phases 15–16
`imaging_core.multimodal` provides trainable attention fusion of image embeddings and numeric clinical observations, with missingness masks and cutoff-aware unit-matched encoding. `imaging_core.longitudinal` compares lesion measurements in a shared registered physical coordinate frame using one-to-one assignment. Unmatched findings are not diagnoses. Requires PyTorch, NumPy and SciPy. Registration, clinical training, text encoding, API integration and validation remain pending. Run `python -m unittest discover -s tests -q` (78 tests passed on CPU).

## Phase 13 upgrade
`imaging_core.foundation_plus` adds DINOv2/ViT token pooling (configure prefix count for checkpoint), a nonlinear projection head, OpenCLIP-compatible image/text similarity, SAM-style box prompting and multilabel distillation. Supply compatible locally acquired weights and checkpoint-specific preprocessing. SAM2/MedSAM predictor compatibility must be tested against installed versions; do not share a mutable predictor across concurrent calls. Similarity and mask ranking scores are not disease probabilities. No automatic registry enrollment or clinical use. nnU-Net and TotalSegmentator integration remain pending. Run `python -m unittest discover -s tests -q` (83 tests passed on CPU, mock foundation backends).

## Phase 13 V3
Adds volumetric_adapters.py: nnU-Net v2 predictor protocol, aligned organ label-map adapter for externally configured TotalSegmentator backends, spacing validation and explicit registry enrollment. Hard masks are not probabilities. Caller must ensure checkpoint-specific preprocessing, orientation and physical alignment; geometry is fixed per adapter instance. No actual TotalSegmentator invocation or real checkpoint tests. 87 local tests passed.

## Phase 13 V4
Adds specialist_embeddings.py: candidate catalog, local checkpoint SHA256 verification, generic trainable embedding projection with optional frozen encoder, and learned fusion of available specialist embeddings with structured clinical data. Candidate entries are not individual working model adapters. Supply model-specific preprocessing and compatible backends. 90 CPU tests passed; no pretrained weights or clinical validation.

## Phase 13 V5
Adds specialist_router.py: modality-specific routing of evaluated embedding predictors, estimated budget accounting including failed calls, fallback, masked transformer token pooling and trainable image/text/clinical attention fusion. Caller supplies comparable validation scores, eval-mode predictors, local tokenizers and checkpoint-specific preprocessing. No actual pretrained models or clinical validation. 93 CPU tests passed.

## Phase 10 expanded research catalog
116 targets (including imaging findings), all 13 regions. Legacy catalog remains default; use `python -m scripts.train_disease --expanded --manifest ... --output ...` for new checkpoints. Prepare local CSV data with `python -m scripts.prepare_disease --csv annotations.csv --root images --output manifest.jsonl --source dataset_name --mapping mapping.json`. CSV columns: patient_id,path,region,modality,sequence (optional), plus mapped annotation columns. Mapping JSON example: {"Effusion":"pleural_effusion"}. Values 1/0 are explicit positive/negative, -1/unknown/blank are omitted. Source-specific patient hashes keep patients together within a source; cross-source patient linkage and near-duplicate detection require separate work. Exact duplicate files are rejected. Splits are deterministic but not stratified; review support report before training. Only use appropriately licensed, de-identified data. No datasets downloaded; no clinical validation. Catalog compatibility is coarse and does not establish protocol suitability. 95 synthetic/local tests passed.

## Phase 21 increment 1
`imaging_core.optimization` adds CPU dynamic INT8 linear quantization, tensor batching, latency benchmarking, numerical parity checks and optional fixed-shape ONNX export. Quantization uses the deprecated PyTorch eager API for current compatibility; migrate to torchao before production. ONNX export and GPU execution not tested. No medical accuracy or speed improvement established. Run `OMP_NUM_THREADS=1 python -m unittest discover -s tests -q` (99 tests passed on CPU).

## Phase 21 increment 2
`imaging_core.runtime` adds a serial, count-bounded LRU model cache, lazy loading, CPU BF16/CUDA FP16 autocast, and backend ranking using supplied parity and latency records. Use immutable checkpoint-version keys. Qualification flags must be supplied from external evaluation; this runtime does not establish clinical validity. Cache capacity is model count, not bytes. CUDA and real medical models were not tested. TensorRT, ONNX Runtime and adaptive engine wiring remain pending. CPU suite: 103 tests passed.

## Phase 21 increment 3
Adds backend_adapters.py with optional single-input/single-output ONNX Runtime predictor (including explicit execution-provider selection), input shape and finite-value checks, and serialized byte-budgeted LRU cache. Cache accounts for parameters/buffers and supplied estimates, not actual GPU allocator usage or peak activations. Load models on CPU before device transfer to avoid transient GPU over-allocation. ONNX Runtime and TensorRT are not installed in the test environment; adapter tests use a mock session. No clinical or performance claims. 106 CPU tests passed.

### Phase 21 increment 4
Adds structured weight masking candidates (not physical channel removal), multi-label teacher/student distillation loss and bounded concurrent job scheduling using declared peak byte estimates. Scheduler is standalone, not yet connected to adaptive inference; CUDA and TensorRT remain untested. CPU suite: 109 tests passed. No medical accuracy or speed improvement established.

## Phase 21 increment 5
Added `optimized_adaptive.py`: binds qualified PyTorch backends to adaptive experts through a byte-bounded cache; cache serializes inference. TensorRT execution-provider factory is separate and requires ONNX Runtime GPU and compatible TensorRT/CUDA. Added physical channel compaction for adjacent linear layers with channelwise activation only; not general convolutional graph pruning. Three new tests; 112 total passed on CPU. TensorRT factory tested with mock, no GPU or medical benchmark. Existing scheduler not connected to cache bridge; real peak memory and concurrent GPU inference remain pending. Research only.

## Phases 17–18 increment 1
Research workstation slice rendering (ZYX), windowing, aligned mask overlays, orthogonal physical distance, and structured draft reports. No browser UI, DICOM orientation handling, persistence or clinical sign-off yet.

## Phases 17–20 research service increment
Run `uvicorn imaging_core.research_service:app --host 127.0.0.1 --port 8080` with FastAPI, uvicorn, NumPy and Pillow installed. Open localhost:8080 for synthetic browser demo and /docs for API contract. Editable drafts are not persisted. No real patient data, authentication, DICOM/FHIR integration or clinical serving. CPU-only candidate container in deployment/; build and cloud deployment not verified. 120 unit tests passed locally, including five direct service-function tests; browser and HTTP end-to-end tests remain pending. Phases 22–25 remain outstanding.

## Persistent research API increment
Run `uvicorn imaging_core.persistent_api:create_app --factory` only with a zero-argument wrapper supplying a local database path, e.g. create `local_app.py` containing `from imaging_core.persistent_api import create_app; app=create_app('research.db')` and run `uvicorn local_app:app --host 127.0.0.1`. Separate API supports volume storage, metadata, PNG slices and immutable draft snapshots. Synthetic or approved deidentified research data only; no authentication, DICOM ingestion, browser wiring or clinical use. SQLite is local development storage, not production infrastructure.

### Workstation increment 4
Run locally with `uvicorn imaging_core.local_workstation:app --host 127.0.0.1 --port 8080` (research only). Three persistent study views, window controls and draft save/retrieve. Ensemble disagreement utility is not calibrated and is not wired into the API. No clinical use, browser end-to-end verification or native DICOM orientation support.

### Workstation V5
Persistent binary masks, optional slice overlays, mask volume/extent metrics, unregistered volume comparison and surface mesh endpoint. Axis-aligned NIfTI loader is optional and not exercised here (nibabel absent); no DICOM ingestion or interactive 3D viewer yet. Hierarchical probability constraints and mask consensus/disagreement utilities are standalone, not live model integrations. 130 CPU unit tests passed. Research only; no real patient data, browser E2E or clinical validation.

### Workstation V6
Restricted axial LPS DICOM dataset adapter (mock decoded datasets tested, actual file ingestion not wired), same-grid integer translation registration, connected-component mask filtering (may remove small true lesions), browser wireframe rotation and two-point in-plane distance measurement. Browser interactions not end-to-end tested. Registration does not establish shared patient coordinates or clinical alignment. No trained-model integration or clinical qualification.

### Phase 17 V7
Browser upload for restricted DICOM/NIfTI, recent study selector, and translation alignment saved as a separate volume. Run `uvicorn imaging_core.local_workstation:app --host 127.0.0.1 --port 8000` after installing deployment/requirements-research.txt. Research/deidentified data only. Upload tests mock NIfTI decoding; real pydicom/nibabel unavailable locally. Registration assumes matching spacing and shape, does not preserve world origin or transfer masks; no affine/deformable registration or live model inference yet. Browser E2E and production upload limits/security remain unverified. 136 CPU tests passed.

### Phase 17 V8
Inject an evaluated research Registry into create_app(path, registry=...). The browser analysis action uses the adaptive engine and stores a union overlay on the original voxel grid, replacing the previous mask. No configured registry means HTTP 503. Synthetic endpoint tests only; no trained model bundled. affine_tools.resample supports explicit ZYX voxel-to-world matrices in a common physical coordinate convention; it does not estimate transforms or persist patient geometry. Automatic affine/deformable registration and browser/real-format qualification remain open. 139 unit tests passed.

### Phase 17 V9
Experimental bounded automatic affine optimizer on matching voxel grids; geometry persistence methods and read endpoint (importers do not populate geometry yet); independent target masks and browser selector. Synthetic tests only. Deformable registration, importer geometry integration and browser E2E remain pending. Union and target mask writes are separate transactions. Research only.

## V10
Experimental same-grid TV-L1 deformable registration with positive Jacobian and non-increasing MSE checks; affine/deformable selection in API and UI. Displacement field not persisted; derived geometry not propagated. Atomic target/union mask writes for AI analysis. 143 CPU tests passed; deformable test is identity only. Real medical decoding and browser E2E remain unverified.

Phase 18 increment 1: restricted DICOM/NIfTI imports now persist voxel-to-RAS geometry atomically; registered output inherits fixed geometry. Structured research report endpoint derives candidate volumes from stored target masks. Evidence IDs identify draft candidates, not immutable model provenance. Real decoding, registration history/fields, orientation-aware UI, report versioning and clinical verification remain pending.

### Phase 18 increment 2
All 13 anatomy regions have research template metadata and catalog target lists. Append-only SQLite report versions preserve source findings and mask hashes, with parent links and SHA-256 integrity checks. These are not tamper-proof against database administrators; mask bytes are not archived, and concurrent mask updates can affect snapshot consistency. API routes added but not independently HTTP-tested. 147 unit tests passed. No clinical sign-off.

### Phase 17 integration V11
Registration outputs now atomically store source IDs, algorithm metadata and optional dense fixed-to-moving voxel displacement (NumPy format). Known incompatible patient grids are rejected, not silently aligned. Unknown geometry remains local. Measurement API maps voxel centers into patient RAS when available; browser uses that API and exposes registration history. Research only. Orientation-aware display for arbitrary oblique acquisitions, real decoder tests, browser end-to-end and trained model validation remain outstanding. Existing Phase 18 code retained.

### Phase 17 V12
Added bounded RAS patient-space reslicing, nearest-neighbor mask overlays, PNG API and separate browser anatomical view. Original data remains unchanged. Three synthetic tests cover identity, oblique geometry and bounds (152 total tests). Importers remain restricted to previously supported orientations; arbitrary oblique import, browser E2E, clinical validation and trained models are not verified. Existing voxel views remain separate from patient-space views.

## Phase 17 V13
Oblique orthogonal DICOM series sorted by slice-normal projection; LPS-to-RAS geometry retained. Orthogonal oblique NIfTI with explicit spatial units supported. Reject shear, irregular slice spacing and unknown units. Tests use simulated decoded objects; actual decoders and browser not verified. 154 tests passed.

Phase 18 V3: version-linked research volume comparisons via POST /v1/report-comparisons. Explicit pairing required; patient identity, chronology and lesion correspondence are not verified. Missing candidates are not interpreted as disease resolution.

### Phase 18 V4
Version-bound segmentation evidence archives with transactional capture, revision inheritance, SHA-256 verification and retrieval API. Research only; source volumes and geometry are not archived by this feature. Legacy versions cannot recover historical masks.

### Phase 18 V5
Research-only review records, technical finding ordering, and version-bound source volume and geometry snapshots. Review identities are self-asserted; no clinical approval or urgency classification is provided. Legacy versions without source evidence cannot be accepted by the new workflow. Source snapshots increase storage usage. API routes are implemented but not end-to-end tested. 159 unit tests passed (two existing quantization deprecation warnings).

### Phase 18 V6: research exports
GET `/v1/report-versions/{key}/export/{format}` supports `pdf`, `fhir`, `dicom-sr`. Exports verify snapshot and archived evidence hashes. PDF and FHIR unit tests passed; DICOM-SR test skipped because pydicom is absent locally. FHIR is a preliminary R4-shaped resource, not externally validated. Basic Text SR uses synthetic UIDs, is unverified and not linked to original DICOM instances; do not import into clinical PACS. No clinical sign-off or authenticated export access is implemented. Test suite: 161 passed, 1 skipped, 2 warnings.

### Phase 18 V7
Region-specific review prompts, catalog compatibility for every target, versioned browser editor and evidence/export links. API integration tests: 163 passed, 1 skipped. Browser interaction and clinical validation remain pending.

### Phase 18 V8
Research review dashboard, study-scoped version history, explicit longitudinal pairing UI, archived voxel-slice preview and checked export downloads. API integration regression and JavaScript syntax checks included. Browser execution, authenticated clinical approval, external FHIR/DICOM conformance and clinical validation remain outstanding. Research-only, no patient-data deployment.

### Phase 19 V1
Local research referral API: POST /v1/integration/referrals with external_id and study_id; GET by returned id; POST /{id}/transition with expected, target and optional report_id; GET /{id}/result for preliminary FHIR report. Idempotency is global to this single local instance. Transitions are manually driven; no background worker, remote HealthGrid connection or authentication. Use synthetic/deidentified research data only. Do not expose publicly.

### Phase 19 V2
Research integration client prototypes: DICOMweb QIDO study search, WADO raw multipart retrieval, STOW multipart submission, FHIR preliminary report PUT (assumed endpoint, not verified HealthGrid contract), restricted HL7 ORM O01 parser. Durable polling worker accepts an injected processor returning a report version ID; bounded retry and lease fencing protect referral state, not processor side effects. Run separately from manual transitions; no lease renewal or automatic model wiring. Mock transport tests only; no live PACS/EHR, webhook delivery, HL7 transport, or inbound authentication. Do not use real patient data or expose publicly.

### Phase 19 V3
Persistent result delivery queue (`imaging_core.delivery.DeliveryQueue`): call `discover()` periodically and `run_once()` with an injected sender that raises on delivery failure. Stable referral keys support receiver deduplication. Delivery is at-least-once, not exactly-once. Dead deliveries require operator intervention. No live HealthGrid connection or authenticated webhook receiver is configured.

### Phase 19 V4
Restricted FHIR R4 resource reads and preliminary report publication with explicit external references; bounded TLS MLLP order client and ACK correlation. No live endpoint or standards conformance validation. Adaptive worker integration remains pending.

### Phase 19 V5
AdaptiveProcessor connects Worker to an explicitly configured acquisition policy and evaluated registry; SignedWebhook sends preliminary results using HMAC-SHA256 over timestamp.delivery-id.raw-body. Receiver must verify signature, timestamp freshness and deduplicate delivery IDs. Use trusted operator-configured endpoints only. Single-host research prototype: retries may create extra report snapshots and concurrent study writers may conflict. No live HealthGrid validation.

### Phase 19 V6
Durable signed webhook inbox with timestamp checks, persistent deduplication and conflicting payload rejection. Standalone receiver; HTTP route and HealthGrid deployment remain pending.

### Phase 19 V7
Opt-in signed webhook HTTP inbox (`create_app(..., webhook_secret=bytes)`), explicit FHIR resource PUT with subject checks, and transactional referral snapshot deduplication. Research only; live HealthGrid contract, authentication, concurrent mask mutation protection and external standards validation remain outstanding.

### Phase 20 increment 1
Added cloud_runtime.py with qualified CPU/GPU selection, declared memory and estimated cost limits, CUDA OOM fallback, verified checkpoint cache and optional GCS streaming. Added candidate CUDA container and synthetic CPU tests. Actual GPU execution, remote worker orchestration, distributed persistence and deployment remain pending.

## Combined Phase 20/21 increment
PostgreSQL queue with fenced leases and bounded retries, internal FastAPI factory, and numerical/mask parity gate. Install psycopg[binary] for PostgreSQL. Queue input keys are immutable content digests; model names must identify immutable versions. Worker execution is injected and must write attempt-specific immutable outputs. Configure private authenticated ingress before use. No live database, GPU, cloud autoscaling or clinical qualification is claimed. Existing optimization modules are preserved.
