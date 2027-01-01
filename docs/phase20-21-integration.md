# Phase 20/21 integration and verification

Research only. Do not use for diagnosis, treatment decisions, patient-data
deployment, or clinical PACS/EHR integration. Numerical agreement does not
establish clinical performance. Neither phase is declared complete.

The cumulative source package was merged additively into `imaging_core/`,
`deployment/`, `scripts/`, and `tests/`. Existing `api/`, model routing,
training pipelines and frontend behavior remain separate. Historical package
notes, including their limitations, are in `phase8-21-package-history.md`.

## Implemented paths

| Capability | Implementation | Qualification still required |
| --- | --- | --- |
| Distributed scheduling | PostgreSQL atomic claims with `SKIP LOCKED`, idempotent submission, bounded retries, token-fenced completion and renewable leases | Production load, failure injection across real hosts |
| Remote API | `cloud_service:create_app`, bearer authentication, explicit experimental opt-in, immutable model allowlist, job submission/status | Private ingress, tenant identities, quotas and streaming ingress limits |
| Shared objects | GCS generation-pinned bounded input reads, SHA-256 verification, create-only attempt outputs | Live GCS IAM, retention, bucket policy and end-to-end execution |
| Adaptive workers | `AdaptiveVolumeHandler` bridges verified NPY volume bytes to existing evaluated adaptive registries | Operator must supply compatible evaluated experts and acquisition policy |
| GPU scaling | GKE Deployment and KEDA PostgreSQL scaler, zero-to-four replicas with bounded scale-down | Actual cluster, node autoscaler, GPU quota, Workload Identity and cost tests |
| Multi-GPU inference | Independent PyTorch replicas, ordered batch gather, explicit device IDs, memory admission estimates and OOM batch halving | Two real GPUs, throughput/memory stress, model-specific tuning |
| ONNX/TensorRT | Actual ONNX Runtime adapter, strict requested provider initialization, disabled implicit CPU fallback | TensorRT/CUDA environment, qualified models and real parity |
| Compression | Dynamic Linear INT8, structured zero-mask pruning, physically compact Linear pairs, masked multilabel distillation loss and optimizer step | Representative data, retraining, held-out metrics and speed measurements |
| Benchmark/parity | Synchronized PyTorch timings, runtime version/device receipts, finite-output numerical and mask Dice agreement | Representative models/inputs, acceptance criteria and real GPU receipts |

Structured pruning zeros channels without changing convolution tensor sizes;
it does not itself promise smaller memory use or faster execution. Linear pair
compaction physically removes channels only when the caller verifies there are
no intervening incompatible consumers. Multi-GPU replicas do not shard a model
that cannot fit on one device. Declared memory estimates exclude unmeasured
workspace overhead; actual CUDA OOM retries reduce batches down to one and then
fail. Model-specific preprocessing is an explicit integration responsibility.

## Run the software checks

Use Python 3.11 or 3.12. Install torch and torchvision from the appropriate CPU
or CUDA index first, then:

```powershell
python -m pip install -r requirements-cloud.txt pytest
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -m pytest tests -q
node --test frontend/tests/*.test.mjs
```

`TEST_DATABASE_URL` enables real PostgreSQL integration tests. Each test creates
and removes its own random `imaging_test_<uuid>` schema; application tables are
not changed. Missing database access produces a skip, not a simulated database
pass. The GitHub regression workflow supplies a disposable PostgreSQL service.
The two-GPU test skips explicitly when two CUDA devices are unavailable.

## Private cloud setup

1. Supply `DATABASE_URL` for the existing Neon project, using TLS and a dedicated
   least-privilege application role. Use the direct URL for initialization:
   `python -m imaging_core.cloud_service initialize`. This is an explicit schema
   operation; the API does not silently initialize the database at startup.
2. Set `MODEL_MANIFEST` to an operator-controlled JSON file. Each model key must
   end in `@<sha256 of model bytes>`. Its value contains `sha256`, `devices`
   (`["cpu"]` or `["cuda"]` after qualification), and either a local `path` or
   `gcs` with `bucket`, `name`, and immutable `generation`. Explicit
   `parity_passed: true` and an `evaluation_reference` are required; these are
   operator attestations, not independently authenticated approval. Optional limits:
   `max_model_bytes`, `max_elements`. Set `engine` to `tensorrt` only on a
   compatible CUDA/TensorRT worker. Model files and receipts are not supplied
   or clinically approved by this integration.
3. Set `CLOUD_API_TOKEN` to a secret of at least 32 characters. Start
   `uvicorn imaging_core.cloud_service:create_app --factory --host 127.0.0.1 --port 8080`.
   Private authenticated ingress is required when binding beyond localhost.
4. Upload prepared NPY tensors to `inputs/<sha256>` in `RESEARCH_BUCKET`, using
   create-only writes. Inputs must match the registered model's shape and
   preprocessing. Submit `POST /v1/jobs` with `model`, `input_key` digest and
   `device`, plus `Authorization: Bearer ...` and
   `X-Research-Mode: experimental`. Poll `GET /v1/jobs/<id>` with the same headers.
5. Start `python -m imaging_core.cloud_service worker` with `WORKER_DEVICE`,
   `DATABASE_URL`, `MODEL_MANIFEST`, `RESEARCH_BUCKET`, and ADC/Workload Identity.
   `MODEL_CACHE` controls the verified model cache directory. It needs writable
   local storage; the default is `/tmp/imaging-models` for Linux containers.
   The worker holds at most one ONNX session. Completed result keys point to
   NPY bytes under model/digest/attempt-specific immutable paths. Authorized
   operators retrieve them from GCS; the API does not return signed URLs.
6. For an evaluated adaptive registry, use `ObjectExecutor(objects,
   {immutable_pipeline_id: AdaptiveVolumeHandler(...)})` with `CloudWorker`.
   Its input is a normalized aligned ZYX NPY volume and output is an NPZ of
   candidate component maps plus a research receipt. Model/policy pipeline IDs
   must change whenever weights, spacing, preprocessing or routing changes.

Jobs execute at least once. Losing a lease prevents result publication but
cannot forcibly cancel native GPU work already executing. Attempt objects may
remain orphaned and require retention/lifecycle rules. There is no exactly-once
guarantee for arbitrary injected side effects. A shared bearer key defines one
trusted operator boundary; this API is not a multi-tenant authorization system.

Build candidate images from the repository root:

```text
docker build -f deployment/Dockerfile.cloud -t imaging-research-cpu .
docker build -f deployment/Dockerfile.gpu -t imaging-research-gpu .
```

The GPU image requires compatible NVIDIA drivers, CUDA and separately installed
TensorRT libraries for TensorRT execution. Resolve and pin a tested package
combination before deployment; these Docker recipes are not hardware-qualified.
Render the GKE manifest with actual image digests, ConfigMaps, Secrets and
service account names. It intentionally creates no public Service or ingress.
The KEDA query includes running attempts, including the final retry, to avoid
scaling active work to zero. Scale-down and pod failures still depend on leases
and idempotent processing for recovery.

References: [KEDA PostgreSQL scaler](https://keda.sh/docs/2.18/scalers/postgresql/),
[ONNX Runtime TensorRT provider](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html),
[Psycopg transactions](https://www.psycopg.org/psycopg3/docs/basic/transactions.html).

## Verification record

On 2027-01-01, the cumulative CPU regression completed with **250 passed,
1 skipped**, plus 15 passing subtests. The explicit skip requires two real CUDA
GPUs. Frontend proxy tests: **12 passed**. Python compilation, JavaScript syntax,
YAML parsing, staged whitespace and installed dependency compatibility checks
passed. No source package file was lost in the additive merge.

**Five live PostgreSQL integration tests passed** against the existing
`novaris-medical-imaging` Neon project (`medical_imaging`, PostgreSQL 17.12).
They verified concurrent idempotent submission and exclusive claims, lease
renewal/expiry and stale-token fencing, bounded retry/backoff, final-attempt
expiry, and worker success/failure transitions. Tests used random temporary
schemas and synthetic digest/model identifiers. Existing application tables
were not migrated or used for test payloads. An early test's three-second
lease expired during network setup; its corrected version uses a 300-second
lease and explicitly expires it in SQL. The complete five-test rerun passed.
The Neon pooled-endpoint test also drove the fix from unsupported startup
options to transaction-local settings. These checks establish database behavior,
not deployment, sustained load capacity or real GPU execution.

The test environment was Windows, Python 3.11.16, PyTorch 2.14.0+cpu,
torchvision 0.29.0, ONNX 1.24.0, ONNX Runtime 1.26.0, NumPy 2.4.6,
Psycopg 3.3.4 and pytest 9.2.0. The local test venv reuses an existing cached
PyTorch environment; no global Python packages were modified. The install
commands above are the portable setup path, rather than the local cache paths.

[The CPU benchmark receipt](verification/phase20-21-cpu-benchmark.json) records
real execution of a tiny randomly initialized synthetic model. FP32, dynamic
Linear INT8 and ONNX CPU were measured with 3 warmups and 20 repetitions.
Numerical and thresholded-mask parity passed for that fixture. INT8 was slower
than FP32 on this fixture; compression does not imply a speed improvement.
These results do not qualify any medical checkpoint. Existing legacy ONNX
export and torch.ao quantization APIs emit deprecation warnings and will need
migration when selecting a future supported PyTorch release.

GCS tests use mocks, and CPU replica tests simulate the multi-device ordering
path. No CUDA, multi-GPU, GPU OOM, TensorRT, live GCS, GKE/KEDA autoscaling,
Docker build, production checkpoint benchmark, or clinical validation has been
performed. Docker is installed locally but its engine is stopped. Deployment
requires a chosen GCP project/bucket, workload identity, GPU quota, a running
container build environment, and model-specific evaluation receipts. No cloud
resources were provisioned and no production deployment was performed.
