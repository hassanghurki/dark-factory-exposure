# Exposure — Stage 1 Run Instructions

## Build and Start

From the `stage-1/` directory, build the Docker image and start the service on port `8000` (or any desired `PORT`):

```sh
docker build -t exposure-stage-1 .
docker run --rm -e PORT=8000 -p 8000:8000 exposure-stage-1
```

Once started, verify readiness:

```sh
curl -sf http://127.0.0.1:8000/health
```

## Notes

- Persistent state (epoch snapshots and CRC32-framed `fsync` WAL) is stored inside the container at `/data` (configurable via `DATA_DIR`) and survives sudden restarts (`docker kill` / `docker start`).
- The service binds to `0.0.0.0:${PORT:-8000}` and makes zero outbound network calls at runtime.
