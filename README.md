# Dark Factory — Exposure Track (Starfield Buildathon 2026)

- **Participant:** Mukarram Mushtaq (`hassanghurki`)
- **Track:** `exposure` (Stages 1–4)
- **Factory Architecture:** 3-seat autonomous BAND factory (`architect`, `builder`, `auditor`) running on Antigravity (`gemini-4-neon`), one isolated room per stage (`room-1.json`–`room-4.json`).

## Stage Deliverables & Verification

| Stage | Folder | Commit SHA | Isolated Harness | Mean `world_N` Quarter Score |
| :--- | :--- | :--- | :--- | :--- |
| Stage 1 | `stage-1/` | `704aa9e1fb90910d0de96e6c7ba503941db640cd` | 8/8 PASS (no overshoot) | 57.32 |
| Stage 2 | `stage-2/` | `ed47a23c193167b1b22ac3c2f00c0031e2694284` | 12/12 PASS (no overshoot) | 64.98 |
| Stage 3 | `stage-3/` | `063b24c215056ef583f3b2d2447b2305fd4d051e` | 6/6 PASS (no overshoot) | 78.20 |
| Stage 4 | `stage-4/` | `f9172a994589354107551cd57c83f08e3c4e8c60` | 6/6 PASS (no overshoot) | 73.49 |

## Reproducing Verification

From the `starfield-buildathon-2026` kickoff repository:

    python -m harness check /path/to/dark-factory-exposure --track exposure
    python -m harness run --track exposure --repo /path/to/dark-factory-exposure --all --mode isolated

See `FACTORY.md` for full factory setup, seat mandates, failure recovery, and runtime notes.
