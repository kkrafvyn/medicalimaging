# Live GPU jobs: verification and deployment status

Neither Phase 20 nor Phase 21 is complete. The existing production image viewer
continues to use its trained polyp ONNX model. This branch prepares a separate
GPU job path; it does not claim a running GPU service or chest X-ray detector.

## Verified in this session

- Initialized `imaging_gpu.imaging_cloud_jobs` in the existing
  `novaris-medical-imaging` Neon project's `medical_imaging` database. Verified
  zero jobs after initialization. Existing application tables were preserved.
  No sample jobs or patient records were inserted.
- Executed the committed `polyp-lesion-unet-v2` model on a public Kvasir-SEG
  research image using CPU ONNX Runtime. Weight SHA256:
  `a3f37593851c821b554aacdd518b068a753a4e1d20d13572e8e7e65eb85bc247`.
  Its graph contains 58 initializer tensors. RGB bilinear resize to 128x128,
  float32 NCHW divided by 255 produced finite 1x1x128x128 logits
  (approximately -12.79746 to 0.78995). This establishes real execution, not
  diagnostic accuracy or GPU performance.
- The real-image GPU qualification command refused this CPU-only machine and
  produced no successful GPU receipt.
- Google Cloud project `medical-518811` has no linked billing account. Both
  billing accounts visible to the signed-in account were closed. The operator
  confirmed there is no prepaid allocation. No billable GPU was launched.

## Implemented software

`DATABASE_SCHEMA=imaging_gpu` selects the scheduler namespace with validated SQL
identifiers and transaction-local search paths, including pooled Neon connections.
Run `python -m imaging_core.cloud_service initialize` with an owner connection
only when creating the schema; runtime credentials should have limited privileges.

`python -m imaging_core.cloud_service run-once` claims at most one eligible job,
renews its fenced lease while executing, and exits. The existing `worker` command
retains continuous polling for explicitly configured deployments.

The GPU image pairs CUDA 12.8/cuDNN 9 with ONNX Runtime GPU 1.26.0. The image has
not been built or executed on GPU in this session. CUDA execution requires actual
hardware, a matching qualification receipt and a model pinned by SHA256. It
disables CPU execution fallback. A CUDA ONNX receipt does not qualify TensorRT;
this deployment path rejects TensorRT until separately qualified.

Prepare representative research inputs as bounded, finite NPY tensors using the
model's actual preprocessing. On the target GPU, run:

```powershell
python -m imaging_core.gpu_qualification --model MODEL.onnx --sha256 WEIGHT_SHA256 --input INPUT.npy --output QUALIFICATION.json
```

The command compares CPU and CUDA logits (absolute tolerance 0.0001, relative
tolerance 0.001), checks thresholded mask Dice >=0.99 at probability 0.65, and
requires profiling evidence of CUDA compute nodes with no CPU compute nodes.
It writes a receipt only after success. Choose representative inputs and a
threshold appropriate to the model; a single example is not dataset evaluation.
Receipts are operator-controlled evidence, not signed remote attestations.

Embed the receipt as `gpu_qualification` in the existing worker manifest entry,
with `devices: ["cuda"]`, `parity_passed: true`, an `evaluation_reference`, and
the verified model digest. Optional `output_format: "receipt_npz"` stores actual
logits plus execution metadata (input/model digests, provider, device, elapsed
inference time and research-only status). Existing NPY output stays supported.

`MODEL_MANIFEST_GCS` accepts a JSON object with `bucket`, `name`, `generation`
and `sha256`. The worker downloads a bounded manifest, pins the object generation
and verifies its checksum. Local `MODEL_MANIFEST` remains supported.

`scripts/render_gpu_job.py` renders Cloud Run Job JSON from explicit project,
region, service identity, immutable Artifact Registry image digest, database
Secret Manager secret name and a pinned manifest-source JSON file. It makes no
cloud calls. The rendered job requests one L4, four CPUs and 16 GiB RAM, one task,
no infrastructure retries and a 300-second timeout. These limits apply per
execution; they are not a global concurrency or spending cap. Dispatch and
autoscaling must enforce separate operator-approved bounds.

## Remaining deployment gates

An active, explicitly authorized billing allocation is required before deploying
GPU resources. After that, actual work remains: API enablement and GPU quota,
least-privilege identities, private GCS storage, image build, model qualification
on the target hardware, qualified manifest publication, runtime secrets, cloud
API deployment, bounded worker dispatch, and authenticated dashboard connection.

The live dashboard must not advertise a connected GPU until a real job completes
through Neon, GCS and the worker and the result is retrieved through the API.
Do not substitute synthetic results when that path is unavailable. Keep operator
keys server-side and separate from inference credentials.

Local numerical-policy and renderer tests use explicit synthetic fixtures. CPU
ONNX tests execute real model weights but do not validate CUDA, multi-GPU,
TensorRT, cloud IAM, GCS access, GPU autoscaling, or clinical performance.
The existing CI regression uses disposable PostgreSQL rather than inserting
test jobs into the live Neon scheduler. All outputs remain research-only and
must never be used for diagnosis or treatment.

Cloud configuration references: [Cloud Run GPU jobs](https://docs.cloud.google.com/run/docs/configuring/jobs/gpu)
and [ONNX Runtime CUDA compatibility](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html).
