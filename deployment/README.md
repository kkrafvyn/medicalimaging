The integrated Phase 20/21 worker/API candidates are documented in
[the integration guide](../docs/phase20-21-integration.md). The notes below
describe the original demo and GPU foundation; they are retained as history.

Research demo only. Build from package root: docker build -f deployment/Dockerfile.research -t imaging-research .
Run locally: docker run --rm -p 127.0.0.1:8080:8080 imaging-research
Cloud Run candidate: deploy built image to a private authenticated service, never allow unauthenticated access. This image is CPU-only and does not include model weights or GPU inference. No cloud deployment or Docker build verified. Do not send patient data. Before real use implement tenant authorization, bounded request streaming, DICOM geometry, persistence, authenticated service identity, model validation and clinician workflow. The API is separate from upstream api/app.py and does not replace it.

## Phase 20 GPU foundation
Dockerfile.gpu is a candidate CUDA image, not a verified build. Its default entrypoint is the existing research demo, not a remote inference endpoint. CloudRuntime provides qualified backend selection, estimated per-inference compute cost, declared peak-memory admission, CUDA OOM fallback to qualified CPU, and a single-model runtime cache. Checkpoint downloads can use generation-pinned GCS objects and SHA-256 verification; use trusted model loaders and weights only. Costs exclude idle time, storage and networking. No distributed queue or shared study storage is implemented here. For deployment, provision private GPU workers, workload identity with read-only model bucket access, durable shared job and study storage, and authenticated internal transport. Do not expose the demo as a clinical service.
