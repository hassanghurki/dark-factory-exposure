# Exposure — Stage 2 Run Instructions

## Build and Start

From the `stage-2/` directory, build the Docker image and start the service on port `8000` (or any desired `PORT`):

```sh
docker build -t exposure-stage-2 .
docker run --rm -e PORT=8000 -p 8000:8000 exposure-stage-2
```

Once started, verify readiness and inspect the operations dashboard:

```sh
curl -sf http://127.0.0.1:8000/health
# Open http://127.0.0.1:8000/dashboard in a browser
```

## Notes

- Persistent state (epoch snapshots and CRC32-framed `fsync` WAL) is stored inside the container at `/data` (configurable via `DATA_DIR`) and survives sudden restarts (`docker kill` / `docker start`).
- `POST /_test/import` accepts both Stage 2 (`exposure.stage2.snapshot.v1`) and Stage 1 (`exposure.stage1.snapshot.v1`) export documents.
- The service binds to `0.0.0.0:${PORT:-8000}`, serves the self-contained operations dashboard at `GET /dashboard`, and makes zero outbound network calls at runtime.
