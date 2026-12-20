# occiptera-cv-training-worker

The CV Foundry training worker (GPU). It fine-tunes a YOLO model on a published dataset version: it
rebuilds the training images from the source video, runs the fine-tuning (`train_yolo.py`) and stores
the model weights in Blob Storage. It takes its work from the Storage Queue `jobs-training` and runs as
the Azure Container Apps Job `cvf-<env>-training` on the T4 profile: the job scales from zero on its
queue, one execution handles one message (`WORKER_MODE=single`), then it exits.

| Part | What it is |
|---|---|
| `training_worker/` | `main.py` (the entry point), `handlers/training.py` and the one-shot script `train_yolo.py` the handler runs as a child process |
| `tests/` | The worker's tests |
| `Dockerfile` | Builds the image `cvf-worker-training` (Ultralytics YOLO and CUDA; built without the layer cache) |
| `requirements_core.txt` | Pins the shared `occiptera-cv-core` package by release tag |

## Develop
```
pip install -r requirements_dev.txt        # needs read access to the core repository (a git `insteadOf` rule with a token that can read it, or `pip install -e ../occiptera-cv-core`)
python -m pytest -q
ruff check --select E9,F63,F7,F82 .
```
The tests run on a CPU; a GPU is needed only to run the worker itself.

## Build the image
```
docker build -t cvf-worker-training .
```

## Deploy
A push to `development` builds the image `cvf-worker-training` and deploys it to the dev job
(`cvf-dev-training`); a manual run of `.github/workflows/deploy.yml` can choose `prod`. The infrastructure
repository owns the job's settings and everything else about it.

## Release a bundle
The runtime bundle for a user's own machine (`bundle.yaml`) is built, signed and uploaded by the infrastructure
repository's `publish-bundle.yml`; this repository only starts it.
1. A bundle version is a tag `bundle-vX.Y.Z` (dotted numbers, new every time, never moved or reused) on a commit that is
   already on `development`. These tags are restricted by a tag ruleset (set by the owner).
2. The tag runs `.github/workflows/bundle.yml` (environment `bundle-dispatch`, secret `BUNDLE_DISPATCH_TOKEN`). It checks the
   tag name and that the commit is on `development`, reads the core tag from `requirements_core.txt`
   (`scripts/bundle_dispatch.py`) and starts `publish-bundle.yml` with role `training`, the version, the tag and the core tag.
3. The owner approves that run on the infrastructure repository's environment. When it succeeds, it opens a pull request in
   the API repository that pins the new version and its manifest hash in `foundry_api/compute/bundles.yaml`; the owner reviews
   and merges it. Until then the API keeps serving the previous version.
