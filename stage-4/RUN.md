# Exposure — Stage 4 Run Instructions

## Build and Start

From the `stage-4/` directory, build the Docker image and start the service on port `8000` (or any desired `PORT`):

```sh
docker build -t exposure-stage-4 .
docker run --rm -e PORT=8000 -p 8000:8000 exposure-stage-4
```

Once started, verify readiness and inspect the operations dashboard:

```sh
curl -sf http://127.0.0.1:8000/health
# Open http://127.0.0.1:8000/dashboard in a browser
```

## Notes

- Persistent state (epoch snapshots and CRC32-framed `fsync` WAL) is stored inside the container at `/data` (configurable via `DATA_DIR`) and survives sudden restarts (`docker kill` / `docker start`).
- `POST /_test/import` accepts Stage 4 (`exposure.stage4.snapshot.v1`), Stage 3 (`exposure.stage3.snapshot.v1`), Stage 2 (`exposure.stage2.snapshot.v1`), and Stage 1 (`exposure.stage1.snapshot.v1`) export documents, preserving pre-export idempotency responses verbatim and enforcing post-import scan and `known` floor days.
- Supports Stage 4 advisory amendments and withdrawals (`POST /advisories/{advisory_id}/amendments`, `POST /advisories/{advisory_id}/withdrawal`), late exploit flags (`since` on `POST /advisories/{advisory_id}/exploited`), late scans up to 14 days prior to the highest accepted day, historical knowledge queries (`as_of=<day>&known=<day>` on `GET /exposures` and `GET /summary`), and accepted risk (`POST /acceptances`).
- The service binds to `0.0.0.0:${PORT:-8000}`, serves the self-contained operations dashboard at `GET /dashboard`, and makes zero outbound network calls at runtime.
