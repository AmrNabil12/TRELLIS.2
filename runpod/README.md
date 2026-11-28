# RunPod worker

The worker wraps Microsoft's TRELLIS.2 pipeline and exporter. Docker checks out revision `75fbf0183001ed9876c8dbb35de6b68552ee08bd` and applies `material-sampling.patch`. The patch also releases decoder intermediates before CuMesh connectivity allocation.

## Worker configuration

Use a 96 GB GPU for `1536_cascade` and a separate 24 GB endpoint for `512`, `1024`, and `1024_cascade`. GPU capacity is checked when submitting and processing a job.

Configure `HF_TOKEN` with access to the image-conditioning and background-removal models loaded by `microsoft/TRELLIS.2-4B`. `API_KEY` optionally enables authentication in the worker API. The RunPod gateway has its own authentication.

The worker detects persistent storage at `/runpod-volume` or `/workspace`. `HF_HOME` stores weights and `TRELLIS2_JOBS_DIR` stores job results. `TRELLIS2_MAX_NUM_TOKENS` defaults to 81920. `TRELLIS2_MODEL_ID` defaults to `microsoft/TRELLIS.2-4B`.

## API

- `GET /ping` reports worker liveness during loading and inference.
- `GET /health` reports model state, GPU capacity, and queue information.
- `POST /jobs` accepts an image and generation parameters. An `Idempotency-Key` makes submission retries reuse one job.
- `GET /jobs/{job_id}` reports progress.
- `GET /jobs/{job_id}/glb` downloads a completed model.
- `POST /generate` performs synchronous generation for clients with a sufficiently long HTTP timeout.

## Build

Push changes to the image workflow repository's main branch or dispatch `build-runpod-image.yml`. The image targets CUDA 12.8 and includes Blackwell support. Update `IMAGE_REV` on RunPod after the build publishes the image.

## Material export

The upstream exporter performs geometry reconstruction and texture projection. The material patch probes sparse-volume support for all-zero samples, retries unsupported samples on the displayed surface, and includes remaining misses in inpainting.

`opaque_material.py` repairs locally inconsistent dark samples with low alpha when the surface is predominantly opaque. Donor samples must agree on color, lie nearby in 3D, and have compatible normals. The correction copies complete material samples and extends colors into UV margins.

The correction uses material and surface evidence across all inputs. It can preserve generated dark markings that have opaque material values. The worker logs recovery counts for inspection.
