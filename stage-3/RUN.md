# Exposure — Stage 3 Run Instructions

## Build and Start

From the `stage-3/` directory, build the Docker image and start the service on port `8000` (or any desired `PORT`):

```sh
docker build -t exposure-stage-3 .
docker run --rm -e PORT=8000 -p 8000:8000 exposure-stage-3
```

Once started, verify readiness and inspect the operations dashboard:

```sh
curl -sf http://127.0.0.1:8000/health
# Open http://127.0.0.1:8000/dashboard in a browser
```

## Notes

- Persistent state (epoch snapshots and CRC32-framed `fsync` WAL) is stored inside the container at `/data` (configurable via `DATA_DIR`) and survives sudden restarts (`docker kill` / `docker start`).
- `POST /_test/import` accepts Stage 3 (`exposure.stage3.snapshot.v1`), Stage 2 (`exposure.stage2.snapshot.v1`), and Stage 1 (`exposure.stage1.snapshot.v1`) export documents.
- Historical reads via `as_of=<day>` are supported on `GET /exposures`, `GET /summary`, and `GET /deployments/{deployment_id}` (for any day from the history floor — `0` on a fresh/Stage-3 state, or the imported `highest_accepted_day` after a Stage 1/2 upgrade import — through the highest accepted day).
- The service binds to `0.0.0.0:${PORT:-8000}`, serves the self-contained operations dashboard at `GET /dashboard`, and makes zero outbound network calls at runtime.
